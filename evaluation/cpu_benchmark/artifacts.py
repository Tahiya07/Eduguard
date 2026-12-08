"""Pinned deployed artifacts: identity verification and the exact paths the benchmark must load.

The expected identities live in ``artifacts.lock.json`` next to this file. Paths there are relative to
the evaluation root (the repository checkout or the transfer bundle), which must hold the deployed
files at the same relative paths as the portable package (``dist/EduGuard``). Nothing here falls back
to another checkpoint: a missing file, an unexpected extra file in a model directory, or a size or
SHA-256 mismatch makes verification fail.

    python -m evaluation.cpu_benchmark.artifacts            # verify and print a table
    python -m evaluation.cpu_benchmark.artifacts --json out.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCK_PATH = Path(__file__).resolve().parent / "artifacts.lock.json"
MODEL_ROLES = ("generator", "bloom_classifier", "retrieval_encoder")


class ArtifactError(RuntimeError):
    """A pinned artifact is missing, altered, or not the one the benchmark actually loaded."""


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            h.update(block)
    return h.hexdigest()


def sha256_lf(path: Path) -> str:
    """SHA-256 of a text file with CRLF normalized to LF (git core.autocrlf rewrites line endings)."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_lock(path: Path = LOCK_PATH) -> dict[str, Any]:
    if not path.is_file():
        raise ArtifactError(f"artifact lock not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def pinned_paths(root: Path = REPO_ROOT, lock: dict[str, Any] | None = None) -> dict[str, Path]:
    lock = lock or load_lock()
    return {role: (root / lock["artifacts"][role]["path"]).resolve() for role in MODEL_ROLES}


def pinned_env(root: Path = REPO_ROOT, lock: dict[str, Any] | None = None) -> dict[str, str]:
    """Settings overrides that point production loaders at the pinned files (absolute paths).

    RETRIEVAL_ENCODER keeps the packaged profile name ``bge-small``; it resolves to
    ``models/bge-small`` relative to the working directory, which workers set to the evaluation root.
    The loaded folder is asserted after loading (see ``assert_loaded``).
    """
    paths = pinned_paths(root, lock)
    return {"GENERATOR_MODEL_PATH": str(paths["generator"]), "BLOOM_MODEL_DIR": str(paths["bloom_classifier"])}


def _file_rows(root: Path, entries: list[dict[str, Any]], with_sha: bool) -> list[dict[str, Any]]:
    rows = []
    for e in entries:
        p = root / e["path"]
        row: dict[str, Any] = {"path": e["path"], "expected_bytes": e["bytes"], "expected_sha256": e["sha256"]}
        if not p.is_file():
            row.update(status="missing", passed=False)
        else:
            st = p.stat()
            row.update(bytes=st.st_size, mtime_ns=st.st_mtime_ns)
            if st.st_size != e["bytes"]:
                row.update(status="size_mismatch", passed=False)
            elif with_sha:
                row["sha256"] = sha256_file(p)
                ok = row["sha256"] == e["sha256"]
                row.update(status="verified" if ok else "sha256_mismatch", passed=ok)
            else:
                row.update(status="size_only", passed=True)
        rows.append(row)
    return rows


def _extra_files(root: Path, art: dict[str, Any]) -> list[str]:
    if art.get("kind") != "directory":
        return []
    base = root / art["path"]
    if not base.is_dir():
        return []
    expected = {e["path"] for e in art["files"]}
    return sorted(p.relative_to(root).as_posix() for p in base.rglob("*")
                  if p.is_file() and p.relative_to(root).as_posix() not in expected)


def verify(root: Path = REPO_ROOT, with_sha: bool = True, lock: dict[str, Any] | None = None) -> dict[str, Any]:
    """Check every pinned model, configuration and dataset file. ``passed`` is False on any problem."""
    lock = lock or load_lock()
    root = root.resolve()
    out: dict[str, Any] = {"root": str(root), "lock": str(LOCK_PATH.relative_to(REPO_ROOT)) if LOCK_PATH.is_relative_to(REPO_ROOT) else str(LOCK_PATH),
                           "lock_sha256": sha256_file(LOCK_PATH), "checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                           "method": "SHA-256 + size" if with_sha else "size only", "artifacts": {}, "config": {}, "datasets": {},
                           "problems": []}
    for role in MODEL_ROLES:
        art = lock["artifacts"][role]
        rows = _file_rows(root, art["files"], with_sha)
        extra = _extra_files(root, art)
        problems = [f"{role}: {r['path']} {r['status']}" for r in rows if not r["passed"]]
        if extra and art.get("extra_files") == "forbidden":
            problems.append(f"{role}: unexpected files in {art['path']}: {', '.join(extra)}")
        out["artifacts"][role] = {"id": art["id"], "path": art["path"], "files": rows, "extra_files": extra,
                                  "passed": not problems}
        out["problems"] += problems
    for key, entry in lock.get("config", {}).items():
        rows = _file_rows(root, [entry], with_sha)
        out["config"][key] = rows[0]
        if not rows[0]["passed"]:
            out["problems"].append(f"config {entry['path']}: {rows[0]['status']} (the evaluation root must hold the packaged .env)")
    for key, entry in lock.get("datasets", {}).items():
        p = root / entry["path"]
        row: dict[str, Any] = {"path": entry["path"], "expected_sha256": entry["sha256"],
                               "reference_sha256_lf": entry.get("reference_sha256_lf")}
        if not p.is_file():
            row.update(status="missing", passed=False)
        else:
            row["sha256"] = sha256_file(p)
            if row["sha256"] == entry["sha256"]:
                row.update(status="verified", passed=True)
            elif entry.get("sha256_lf") and sha256_lf(p) == entry["sha256_lf"]:
                row.update(status="verified_content_lf_normalized", passed=True,
                           note="bytes differ only in line endings (git autocrlf); content hash matches")
            else:
                row.update(status="sha256_mismatch", passed=False)
        out["datasets"][key] = row
        if not row["passed"]:
            out["problems"].append(f"dataset {entry['path']}: {row['status']}")
    out["passed"] = not out["problems"]
    return out


def require_verified(root: Path = REPO_ROOT, with_sha: bool = True) -> dict[str, Any]:
    result = verify(root, with_sha)
    if not result["passed"]:
        raise ArtifactError("deployed artifact verification failed:\n  " + "\n  ".join(result["problems"]))
    return result


def file_snapshot(result: dict[str, Any]) -> dict[str, list[int]]:
    """Size and mtime of every verified model file, so workers can detect a swap after verification."""
    snap: dict[str, list[int]] = {}
    for art in result["artifacts"].values():
        for r in art["files"]:
            snap[r["path"]] = [r["bytes"], r["mtime_ns"]]
    return snap


def check_snapshot(root: Path, snapshot: dict[str, list[int]]) -> None:
    changed = []
    for rel, (size, mtime) in snapshot.items():
        p = root / rel
        if not p.is_file():
            changed.append(f"{rel} (missing)")
            continue
        st = p.stat()
        if st.st_size != size or st.st_mtime_ns != mtime:
            changed.append(rel)
    if changed:
        raise ArtifactError("pinned model files changed after verification: " + ", ".join(changed))


def _same(a: Any, b: Path) -> bool:
    try:
        return Path(str(a)).resolve() == b.resolve()
    except (OSError, ValueError):
        return False


def assert_loaded(role: str, loaded: Any, root: Path = REPO_ROOT) -> dict[str, Any]:
    """Raise unless the production loader actually used the pinned path for ``role``."""
    expected = pinned_paths(root)[role]
    ok = _same(loaded, expected)
    rec = {"check": f"{role}_loaded_from_pinned_path", "value": str(loaded), "expected": str(expected), "passed": ok}
    if not ok:
        raise ArtifactError(f"{role} was loaded from {loaded}, not the pinned deployed artifact {expected}")
    return rec


def markdown_table(result: dict[str, Any], lock: dict[str, Any] | None = None) -> list[str]:
    lock = lock or load_lock()
    lines = ["| Role | Identifier | Path | Format / quantization | Bytes | SHA-256 | Status |", "|---|---|---|---|---:|---|---|"]
    for role in MODEL_ROLES:
        art = lock["artifacts"][role]
        res = result["artifacts"].get(role, {})
        for e, r in zip(art["files"], res.get("files", [])):
            if not e.get("primary"):
                continue
            lines.append(f"| {role} | {art['id']} | `{e['path']}` | {art['format']} | {e['bytes']:,} | `{e['sha256']}` | {r.get('status')} |")
        others = [r for e, r in zip(art["files"], res.get("files", [])) if not e.get("primary")]
        if others:
            ok = sum(1 for r in others if r.get("passed"))
            lines.append(f"| {role} | (other files) | `{art['path']}` | — | — | see `artifact_verification.json` | {ok}/{len(others)} verified |")
    return lines


# ---- lock creation (run once on the build machine, against the built package) ----------------
def _entries(root: Path, rel_paths: list[str], primary: str) -> list[dict[str, Any]]:
    return [{"path": rel, "bytes": (root / rel).stat().st_size, "sha256": sha256_file(root / rel),
             **({"primary": True} if rel == primary else {})} for rel in rel_paths]


def write_lock(package_root: Path, source_root: Path, out: Path = LOCK_PATH) -> dict[str, Any]:
    pkg = package_root.resolve()
    gen = "models/gguf/qwen15b_multitask_eduguard_v3_9_q4_k_m.gguf"
    clf_dir = "models/qwen_bloom_federated0.5B_fedprox_iid_r20_best_r20_merged"
    enc_dir = "models/bge-small"
    clf_files = sorted(p.relative_to(pkg).as_posix() for p in (pkg / clf_dir).rglob("*") if p.is_file())
    enc_files = sorted(p.relative_to(pkg).as_posix() for p in (pkg / enc_dir).rglob("*") if p.is_file())
    src_clf = source_root / clf_dir / "model.safetensors"
    manifest = json.loads((source_root / "data/multitask_bloom_rewrite_separate_eduguard_v3_9/dataset_manifest.json")
                          .read_text(encoding="utf-8")).get("generated_files_sha256", {})

    def dataset(rel: str, manifest_key: str | None) -> dict[str, Any]:
        p = source_root / rel
        return {"path": rel, "bytes": p.stat().st_size, "sha256": sha256_file(p), "sha256_lf": sha256_lf(p),
                "reference_sha256_lf": manifest.get(manifest_key) if manifest_key else None,
                "reference_source": ("data/multitask_bloom_rewrite_separate_eduguard_v3_9/dataset_manifest.json "
                                     "generated_files_sha256 (LF line endings)") if manifest_key else None}

    lock = {
        "schema": "eduguard-cpu-benchmark-artifact-lock/1",
        "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "recorded_from": {
            "models_and_config": f"{pkg} (portable package written by build_exe.bat; models by scripts/copy_runtime_models.bat)",
            "datasets": "repository checkout",
        },
        "hash_provenance": ("Hashes were computed from the files of the built portable package on the build machine. "
                            "No independently published hashes exist for the GGUF or the classifier; see each "
                            "artifact's 'provenance' for the cross-checks against the source files."),
        "artifacts": {
            "generator": {
                "id": "multitask_eduguard_v3_9_q4_k_m", "kind": "file", "path": gen,
                "description": "Qwen2.5-1.5B multitask EduGuard v3.9 generator (QA, summarization, Bloom rewrite)",
                "base_model": "Qwen2.5-1.5B (merged multitask fine-tune v3.9)", "format": "GGUF Q4_K_M",
                "expected_gguf_metadata": {"general.architecture": "qwen2", "general.file_type": "15", "general.size_label": "1.5B"},
                "files": _entries(pkg, [gen], gen),
                "provenance": {"source_path": gen, "source_sha256": sha256_file(source_root / gen),
                               "note": "the packaged file is a byte-identical copy of the repository file"},
            },
            "bloom_classifier": {
                "id": "fedprox_iid_r20_best_r20_merged", "kind": "directory", "path": clf_dir, "extra_files": "forbidden",
                "description": "Bloom classifier: Qwen2.5-0.5B-Instruct, FedProx, IID, round 20 best, merged",
                "base_model": "Qwen2.5-0.5B-Instruct", "format": "safetensors, FP16 storage (loaded as FP32 on CPU)",
                "expected_runtime_dtype_cpu": "float32",
                "files": _entries(pkg, clf_files, f"{clf_dir}/model.safetensors"),
                "provenance": {"source_dir": clf_dir, "source_model_safetensors_sha256": sha256_file(src_clf),
                               "source_model_safetensors_bytes": src_clf.stat().st_size, "source_storage": "float32",
                               "export_script": "scripts/export_classifier_fp16.py",
                               "note": ("the packaged model.safetensors is the FP16 export of the FP32 source; tokenizer and "
                                        "chat template files are byte-identical to the source; config.json differs only in "
                                        "its dtype field. Check with verify_classifier_export.py.")},
            },
            "retrieval_encoder": {
                "id": "BAAI/bge-small-en-v1.5", "kind": "directory", "path": enc_dir, "extra_files": "allowed",
                "description": "Retrieval encoder", "format": "safetensors (transformers)",
                "files": _entries(pkg, enc_files, f"{enc_dir}/model.safetensors"),
                "provenance": {"note": "packaged files are byte-identical to the repository models/bge-small files"},
            },
        },
        "config": {"env": {"path": ".env", "bytes": (pkg / ".env").stat().st_size, "sha256": sha256_file(pkg / ".env"),
                           "source": "dist/EduGuard/.env (written by build_exe.bat)"}},
        "datasets": {
            "figshare_test": dataset("data/figshare_bloom_v1_test.csv", None),
            "qa_test": dataset("data/multitask_bloom_rewrite_separate_eduguard_v3_9/qa/test.jsonl", "qa/test.jsonl"),
            "summarization_test": dataset("data/multitask_bloom_rewrite_separate_eduguard_v3_9/summarization/test.jsonl",
                                          "summarization/test.jsonl"),
            "rewrite_test": dataset("data/multitask_bloom_rewrite_separate_eduguard_v3_9/bloom_rewrite/test.jsonl",
                                    "bloom_rewrite/test.jsonl"),
        },
    }
    lib = pkg / "backend" / "_internal" / "llama_cpp" / "lib"
    lock["runtime"] = {
        "reference_environment": ".venv-build (the environment build_exe.bat packaged)",
        "python": "3.10.11",
        "requirements": "evaluation/cpu_benchmark/requirements-packaged-reference.txt",
        "llama_cpp_libraries": {p.name: sha256_file(p) for p in sorted(lib.glob("*.dll"))} if lib.is_dir() else {},
        "llama_cpp_libraries_source": "dist/EduGuard/backend/_internal/llama_cpp/lib",
    }
    for key, d in lock["datasets"].items():
        if d["reference_sha256_lf"] and d["reference_sha256_lf"] != d["sha256_lf"]:
            raise ArtifactError(f"dataset {d['path']} does not match its manifest reference hash")
    out.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    return lock


def _print(result: dict[str, Any]) -> None:
    for role, art in result["artifacts"].items():
        for r in art["files"]:
            print(f"{'OK ' if r['passed'] else 'FAIL'} {role:18s} {r['path']}  {r['status']}")
        if art["extra_files"]:
            print(f"     {role:18s} extra files: {', '.join(art['extra_files'])}")
    for key, r in {**result["config"], **result["datasets"]}.items():
        print(f"{'OK ' if r['passed'] else 'FAIL'} {key:18s} {r['path']}  {r['status']}")
    print("PASSED" if result["passed"] else "FAILED:\n  " + "\n  ".join(result["problems"]))


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify the pinned deployed EduGuard artifacts.")
    ap.add_argument("--root", default=str(REPO_ROOT), help="evaluation root holding models/, data/ and .env")
    ap.add_argument("--json", help="write the verification result to this file")
    ap.add_argument("--write-lock", nargs=2, metavar=("PACKAGE_ROOT", "SOURCE_ROOT"),
                    help="build machine only: record the lock from the built package (dist/EduGuard) and the repository")
    args = ap.parse_args()
    if args.write_lock:
        lock = write_lock(Path(args.write_lock[0]), Path(args.write_lock[1]))
        print(f"wrote {LOCK_PATH} ({sum(len(a['files']) for a in lock['artifacts'].values())} model files)")
        return 0
    result = verify(Path(args.root))
    _print(result)
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
