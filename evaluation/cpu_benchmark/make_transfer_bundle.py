"""Build a self-contained folder for running the CPU benchmark on another Windows computer.

The bundle is an evaluation root laid out like the portable package:

    <dest>/
      backend/, *.py, privacy/, training/, ...   application source (working tree, incl. uncommitted edits)
      input_vocab.txt, experiments/multitask_bloom_rewrite/prompts.py   runtime data files of the backend
      evaluation/cpu_benchmark/                   this suite (results/ excluded)
      models/...                                  deployed model files, copied from the built package
      .env                                        the packaged .env (dist/EduGuard/.env)
      data/...                                    the four benchmark datasets
      wheelhouse/                                 llama_cpp_python 0.3.35 repacked from .venv-build (+ optional wheels)
      BUNDLE_MANIFEST.json                        SHA-256 of every file, git commit, sources

Sources are only read. Every copied model, config and dataset file is checked against
artifacts.lock.json; any mismatch aborts the bundle.

    .venv-build\\Scripts\\python.exe -m evaluation.cpu_benchmark.make_transfer_bundle --dest D:\\EduGuardBench
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.cpu_benchmark import artifacts  # noqa: E402

EXCLUDED_DIRS = ("dist/", "build/", "frontend/", "paper/", "models/", "data/", "artifacts/", "node_modules/",
                 "evaluation/cpu_benchmark/results/", "tests/")
RUNTIME_DATA_FILES = ("input_vocab.txt", "experiments/multitask_bloom_rewrite/prompts.py")
SUITE_DIR = "evaluation/cpu_benchmark/"
WHEEL_DIST = "llama_cpp_python"


def _git(*args: str) -> str | None:
    try:
        res = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=60)
        return res.stdout if res.returncode == 0 else None
    except Exception:
        return None


def code_files() -> list[str]:
    listed = _git("ls-files", "--cached", "--others", "--exclude-standard")
    if listed is None:
        raise SystemExit("git is required to list the source files (git ls-files failed)")
    out = set()
    for rel in listed.splitlines():
        rel = rel.strip()
        if not rel or not (REPO_ROOT / rel).is_file():
            continue
        if rel.startswith(SUITE_DIR) and not rel.startswith(SUITE_DIR + "results/"):
            out.add(rel)
        elif rel.endswith(".py") and not rel.startswith(EXCLUDED_DIRS) and "/results/" not in rel:
            out.add(rel)
    # The suite may be untracked and partly git-ignored; include it explicitly.
    for p in (REPO_ROOT / SUITE_DIR).rglob("*"):
        rel = p.relative_to(REPO_ROOT).as_posix()
        if p.is_file() and "/results/" not in rel + "/" and "__pycache__" not in rel:
            out.add(rel)
    out.update(f for f in RUNTIME_DATA_FILES if (REPO_ROOT / f).is_file())
    out.add("evaluation/__init__.py")
    return sorted(f for f in out if (REPO_ROOT / f).is_file() and "__pycache__" not in f)


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def repack_installed_wheel(site_packages: Path, dest_dir: Path, dist: str = WHEEL_DIST) -> tuple[Path, list[str]]:
    """Write the installed distribution back into a wheel (same files, regenerated RECORD).

    RECORD entries that are no longer on disk are skipped and returned; the package directory itself
    (``llama_cpp/``, which holds the DLLs the runtime loads) must be complete.
    """
    infos = sorted(site_packages.glob(f"{dist}-*.dist-info"))
    if len(infos) != 1:
        raise SystemExit(f"expected one {dist} installation in {site_packages}, found {len(infos)}")
    info = infos[0]
    version = info.name[len(dist) + 1:-len(".dist-info")]
    tag = next(l.split(":", 1)[1].strip() for l in (info / "WHEEL").read_text(encoding="utf-8").splitlines()
               if l.startswith("Tag:"))
    skip = {f"{info.name}/{n}" for n in ("RECORD", "INSTALLER", "REQUESTED", "direct_url.json")}
    rows = list(csv.reader(io.StringIO((info / "RECORD").read_text(encoding="utf-8"))))
    listed = [r[0] for r in rows if r and r[0] not in skip and not r[0].startswith("..")
              and "__pycache__" not in r[0] and not r[0].endswith(".pyc")]
    missing = [rel for rel in listed if not (site_packages / rel).is_file()]
    package_dir = dist.replace("_python", "") + "/"
    if any(rel.startswith(package_dir) for rel in missing):
        raise SystemExit(f"installed {dist} is incomplete: {[m for m in missing if m.startswith(package_dir)]}")
    files = [rel for rel in listed if rel not in missing]
    dest_dir.mkdir(parents=True, exist_ok=True)
    whl = dest_dir / f"{dist}-{version}-{tag}.whl"
    record = io.StringIO()
    writer = csv.writer(record, lineterminator="\n")
    with zipfile.ZipFile(whl, "w", zipfile.ZIP_DEFLATED) as z:
        for rel in files:
            data = (site_packages / rel).read_bytes()
            z.writestr(rel, data)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            writer.writerow([rel, f"sha256={digest}", len(data)])
        writer.writerow([f"{info.name}/RECORD", "", ""])
        z.writestr(f"{info.name}/RECORD", record.getvalue())
    return whl, missing


def download_wheels(python: Path, wheelhouse: Path) -> None:
    reqs = [l for l in (REPO_ROOT / SUITE_DIR / "requirements-packaged-reference.txt").read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#") and not l.lower().startswith(WHEEL_DIST)]
    with tempfile.TemporaryDirectory() as tmp:
        req = Path(tmp) / "req.txt"
        req.write_text("\n".join(reqs) + "\n", encoding="utf-8")
        cmd = [str(python), "-m", "pip", "download", "--only-binary=:all:", "--no-deps", "--platform", "win_amd64",
               "--python-version", "3.10", "--implementation", "cp", "-d", str(wheelhouse), "-r", str(req),
               "--extra-index-url", "https://download.pytorch.org/whl/cpu"]
        print("Downloading wheels (network):", " ".join(cmd[3:8]), "...", flush=True)
        subprocess.run(cmd, check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dest", required=True, help="new or empty folder for the bundle")
    ap.add_argument("--package-root", default=str(REPO_ROOT / "dist" / "EduGuard"),
                    help="built portable package holding the deployed models and .env (default dist/EduGuard)")
    ap.add_argument("--wheel-venv", default=str(REPO_ROOT / ".venv-build"),
                    help="environment whose installed llama_cpp_python is repacked (default .venv-build)")
    ap.add_argument("--download-wheels", action="store_true",
                    help="also download every other pinned wheel, so setup on the target needs no internet")
    ap.add_argument("--include-classifier-source", action="store_true",
                    help="also copy the FP32 classifier source (1.98 GB) for verify_classifier_export.py")
    args = ap.parse_args()

    dest = Path(args.dest).resolve()
    pkg = Path(args.package_root).resolve()
    if dest.exists() and any(dest.iterdir()):
        raise SystemExit(f"{dest} exists and is not empty")
    if dest == REPO_ROOT or REPO_ROOT in dest.parents:
        raise SystemExit("choose a destination outside the repository")
    lock = artifacts.load_lock()
    manifest: dict[str, Any] = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                "source_repository": str(REPO_ROOT), "package_root": str(pkg),
                                "git_commit": (_git("rev-parse", "HEAD") or "").strip() or None,
                                "git_uncommitted_changes": (_git("status", "--porcelain") or "").splitlines(),
                                "lock_sha256": artifacts.sha256_file(artifacts.LOCK_PATH), "files": {}}

    files = code_files()
    print(f"Copying {len(files)} source files...", flush=True)
    for rel in files:
        _copy(REPO_ROOT / rel, dest / rel)
        manifest["files"][rel] = {"source": "repository", "sha256": artifacts.sha256_file(dest / rel)}

    print("Copying deployed models and the packaged .env (with SHA-256 verification)...", flush=True)
    entries = [e for art in lock["artifacts"].values() for e in art["files"]] + list(lock["config"].values())
    for e in entries:
        src = pkg / e["path"]
        if not src.is_file():
            raise SystemExit(f"deployed file missing from the package: {src}")
        _copy(src, dest / e["path"])
        sha = artifacts.sha256_file(dest / e["path"])
        if sha != e["sha256"]:
            raise SystemExit(f"{e['path']}: copied SHA-256 {sha} differs from the lock {e['sha256']}")
        manifest["files"][e["path"]] = {"source": f"package:{e['path']}", "sha256": sha}

    print("Copying datasets...", flush=True)
    for d in lock["datasets"].values():
        _copy(REPO_ROOT / d["path"], dest / d["path"])
        manifest["files"][d["path"]] = {"source": "repository", "sha256": artifacts.sha256_file(dest / d["path"])}

    if args.include_classifier_source:
        art = lock["artifacts"]["bloom_classifier"]
        src_dir = REPO_ROOT / art["provenance"]["source_dir"]
        out_dir = dest / "provenance" / "classifier_fp32_source"
        print(f"Copying FP32 classifier source from {src_dir}...", flush=True)
        for p in src_dir.iterdir():
            if p.is_file():
                _copy(p, out_dir / p.name)
                rel = (out_dir / p.name).relative_to(dest).as_posix()
                manifest["files"][rel] = {"source": f"repository:{p.relative_to(REPO_ROOT).as_posix()}",
                                          "sha256": artifacts.sha256_file(out_dir / p.name)}

    wheelhouse = dest / "wheelhouse"
    site = Path(args.wheel_venv) / "Lib" / "site-packages"
    whl, skipped = repack_installed_wheel(site, wheelhouse)
    manifest["repacked_wheel"] = {"file": whl.name, "source": str(site),
                                  "record_entries_not_on_disk": skipped,
                                  "note": "top-level build outputs (headers, import libraries, CMake files) absent from the "
                                          "source installation; the runtime loads llama_cpp/lib/*.dll, which are included"}
    print(f"Repacked {whl.name} from {site} ({len(skipped)} RECORD entries not on disk were skipped)", flush=True)
    if args.download_wheels:
        download_wheels(Path(args.wheel_venv) / "Scripts" / "python.exe", wheelhouse)
    for p in sorted(wheelhouse.glob("*.whl")):
        rel = p.relative_to(dest).as_posix()
        manifest["files"][rel] = {"source": "repacked from " + str(site) if p == whl else "pip download",
                                  "sha256": artifacts.sha256_file(p)}

    (dest / "evaluation" / "cpu_benchmark" / "results").mkdir(parents=True, exist_ok=True)
    (dest / "BUNDLE_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    result = artifacts.verify(dest)
    print("Bundle artifact verification:", "PASSED" if result["passed"] else "FAILED " + "; ".join(result["problems"]))
    total = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file())
    print(f"Bundle ready: {dest} ({total / 2**30:.2f} GB, {len(manifest['files'])} files in BUNDLE_MANIFEST.json)")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
