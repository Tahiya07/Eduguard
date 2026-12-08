"""Preflight for the EduGuard CPU benchmark: is this machine ready to evaluate the deployed artifacts?

Checks Python and package versions against the packaged reference environment, CPU-only PyTorch,
the llama.cpp build (library hashes and an actual CPU execution test), the exact model paths and
SHA-256 hashes, the packaged .env, offline loading, available RAM and disk, and the datasets.
Nothing is downloaded and nothing outside the output file is written.

    python -m evaluation.cpu_benchmark.preflight
    python -m evaluation.cpu_benchmark.preflight --profile ctx2048 --json preflight.json

Exit code 0 = no FAIL. WARN items are recorded but do not block a run.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.cpu_benchmark import artifacts, device_guard, profiles  # noqa: E402

HERE = Path(__file__).resolve().parent
REQUIREMENTS = HERE / "requirements-packaged-reference.txt"
DEFAULT_OUTPUT = HERE / "results"
# Estimate from artifact sizes, not from measurements: FP32 classifier ~1.98 GB (2 x the FP16 file),
# GGUF 0.99 GB mapped, KV cache for 4096 tokens ~0.12 GB, plus Python/torch/BGE overhead. Below it the
# run still works but latencies include paging, so it is a WARN recorded with the results.
RAM_WARN_GB = 4.0
DISK_FAIL_GB, DISK_WARN_GB = 1.0, 5.0


def _row(group: str, name: str, status: str, value: Any = None, expected: Any = None, note: str = "") -> dict[str, Any]:
    return {"group": group, "check": name, "status": status, "value": value, "expected": expected, "note": note}


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def reference_requirements() -> dict[str, str]:
    reqs = {}
    for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "==" in line:
            name, version = line.split("==", 1)
            reqs[_norm(name)] = version.strip()
    return reqs


def check_python(lock: dict[str, Any], strict: str) -> list[dict[str, Any]]:
    rows = [_row("system", "os", "PASS" if sys.platform == "win32" and platform.machine().endswith("64") else "WARN",
                 platform.platform(), "Windows x64", "the packaged reference environment is Windows x64")]
    want = lock["runtime"]["python"]
    have = platform.python_version()
    if have == want:
        status = "PASS"
    elif have.rsplit(".", 1)[0] == want.rsplit(".", 1)[0]:
        status = "WARN"
    else:
        status = strict
    rows.append(_row("software", "python_version", status, have, want, f"executable {sys.executable}"))
    return rows


def check_packages(strict: str) -> list[dict[str, Any]]:
    rows = []
    mismatched = []
    for name, want in reference_requirements().items():
        try:
            have = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            have = None
        if have != want:
            mismatched.append({"package": name, "installed": have, "reference": want})
    rows.append(_row("software", "packages_match_packaged_reference", "PASS" if not mismatched else strict,
                     mismatched or "all match", f"{REQUIREMENTS.name} ({len(reference_requirements())} packages)"))
    return rows


def check_torch() -> list[dict[str, Any]]:
    try:
        import torch
    except Exception as exc:
        return [_row("cpu", "torch_import", "FAIL", str(exc))]
    cpu_wheel = torch.version.cuda is None
    return [
        _row("cpu", "torch_cpu_only_build", "PASS" if cpu_wheel else "WARN", f"{torch.__version__} (cuda={torch.version.cuda})",
             "CPU wheel (torch.version.cuda is None)",
             "" if cpu_wheel else "CUDA wheel: the benchmark hides GPUs, but the packaged app ships the CPU wheel"),
        _row("cpu", "torch_threads", "INFO", torch.get_num_threads()),
    ]


def check_llama(lock: dict[str, Any], strict: str, run_cpu_test: bool) -> list[dict[str, Any]]:
    rows = []
    try:
        import llama_cpp
    except Exception as exc:
        return [_row("cpu", "llama_cpp_import", "FAIL", str(exc))]
    supports = bool(llama_cpp.llama_supports_gpu_offload())
    rows.append(_row("cpu", "llama_cpp_build_cpu_only", "PASS" if not supports else "WARN", f"supports_gpu_offload={supports}",
                     "False (CPU-only build, as packaged)",
                     "" if not supports else "GPU-capable build: the benchmark forces n_gpu_layers=0 and verifies it"))
    info = llama_cpp.llama_print_system_info()
    rows.append(_row("cpu", "llama_cpp_system_info", "INFO", info.decode() if isinstance(info, bytes) else str(info)))
    lib_dir = Path(llama_cpp.__file__).parent / "lib"
    expected = lock["runtime"].get("llama_cpp_libraries", {})
    actual = {p.name: artifacts.sha256_file(p) for p in sorted(lib_dir.glob("*.dll"))} if lib_dir.is_dir() else {}
    diff = sorted(n for n in set(expected) | set(actual) if expected.get(n) != actual.get(n))
    rows.append(_row("cpu", "llama_cpp_libraries_match_package", "PASS" if expected and not diff else strict,
                     diff or "identical", "SHA-256 of dist/EduGuard/backend/_internal/llama_cpp/lib/*.dll",
                     "" if not diff else "a different llama.cpp build changes CPU kernels and therefore timings"))
    if run_cpu_test:
        rows.append(_llama_cpu_execution())
    return rows


_LLAMA_TEST = r"""
import json, sys, time
from llama_cpp import Llama
t = time.perf_counter()
llm = Llama(model_path=sys.argv[1], n_gpu_layers=0, n_ctx=256, n_threads=4, use_mmap=True, verbose=False)
load = time.perf_counter() - t
t = time.perf_counter()
out = llm("The capital of France is", max_tokens=4, temperature=0.0)
gen = time.perf_counter() - t
print(json.dumps({"n_gpu_layers_effective": int(llm.model_params.n_gpu_layers), "load_s": round(load, 2),
                  "generate_4_tokens_s": round(gen, 2), "completion_tokens": out["usage"]["completion_tokens"],
                  "metadata": {k: llm.metadata.get(k) for k in ("general.architecture", "general.file_type", "general.size_label")}}))
"""


def _llama_cpu_execution() -> dict[str, Any]:
    gguf = artifacts.pinned_paths()["generator"]
    if not gguf.is_file():
        return _row("cpu", "llama_cpp_cpu_execution", "FAIL", None, note=f"{gguf} missing")
    env = {**profiles.child_env(), **device_guard.OFFLINE_ENV, **device_guard.CPU_ENV}
    try:
        res = subprocess.run([sys.executable, "-c", _LLAMA_TEST, str(gguf)], capture_output=True, text=True, env=env,
                             timeout=600, cwd=REPO_ROOT)
        data = json.loads(res.stdout.strip().splitlines()[-1])
    except Exception as exc:
        return _row("cpu", "llama_cpp_cpu_execution", "FAIL", None, note=f"test process failed: {exc}")
    expected = artifacts.load_lock()["artifacts"]["generator"]["expected_gguf_metadata"]
    ok = data["n_gpu_layers_effective"] == 0 and data["completion_tokens"] > 0 and \
        all(str(data["metadata"].get(k)) == v for k, v in expected.items())
    return _row("cpu", "llama_cpp_cpu_execution", "PASS" if ok else "FAIL", data,
                {"n_gpu_layers_effective": 0, "metadata": expected},
                "pinned GGUF loaded with n_gpu_layers=0 and generated 4 tokens (CUDA/ROCm/Vulkan devices hidden)")


_OFFLINE_TEST = r"""
import json, os, sys
sys.path.insert(0, sys.argv[1])
from evaluation.cpu_benchmark import device_guard, profiles, artifacts
device_guard.install_network_guard()
import transformers
paths = artifacts.pinned_paths()
out = {}
for role in ("bloom_classifier", "retrieval_encoder"):
    cfg = transformers.AutoConfig.from_pretrained(str(paths[role]), local_files_only=True)
    tok = transformers.AutoTokenizer.from_pretrained(str(paths[role]), local_files_only=True)
    out[role] = {"model_type": cfg.model_type, "tokenizer": type(tok).__name__}
out["classifier_num_labels"] = getattr(transformers.AutoConfig.from_pretrained(str(paths["bloom_classifier"])), "num_labels", None)
import backend.service  # the production code imports from this evaluation root
out["settings"] = [(c["check"], c["value"], c["passed"]) for c in profiles.check_effective_settings(sys.argv[2])]
from backend.config import settings
out["generator_model_path"] = str(settings.generator_model_path)
out["bloom_model_dir"] = str(settings.bloom_model_dir)
out["blocked_connections"] = device_guard.blocked_connections()
print(json.dumps(out))
"""


def check_offline(profile: str) -> list[dict[str, Any]]:
    """Load configs and tokenizers of the pinned folders and import the backend with the benchmark's env."""
    empty_cache = HERE / "results" / "_preflight_no_hf_cache"
    env = {**profiles.child_env(), **device_guard.OFFLINE_ENV, **device_guard.CPU_ENV, **profiles.PROFILES[profile]["env"],
           **artifacts.pinned_env(), "HF_HOME": str(empty_cache), "HF_HUB_CACHE": str(empty_cache / "hub"),
           "DATA_DIR": str(empty_cache / "data"), "EDUGUARD_WARMUP_ON_STARTUP": "0"}
    res = None
    try:
        res = subprocess.run([sys.executable, "-c", _OFFLINE_TEST, str(REPO_ROOT), profile], capture_output=True,
                             text=True, env=env, timeout=600, cwd=REPO_ROOT)
        data = json.loads(res.stdout.strip().splitlines()[-1])
    except Exception as exc:
        tail = res.stderr[-800:] if res is not None else ""
        return [_row("offline", "offline_local_loading_and_backend_import", "FAIL", None, note=f"{exc} {tail}")]
    finally:
        shutil.rmtree(empty_cache, ignore_errors=True)
    rows = [_row("offline", "offline_local_loading_and_backend_import",
                 "PASS" if not data["blocked_connections"] else "FAIL",
                 {k: data[k] for k in ("bloom_classifier", "retrieval_encoder", "classifier_num_labels", "blocked_connections")},
                 note="HF offline, empty HF cache, outbound connections refused")]
    bad = [s for s in data["settings"] if not s[2]]
    rows.append(_row("config", f"effective_settings_profile_{profile}", "PASS" if not bad else "FAIL",
                     bad or "all match", profiles.PROFILES[profile]["description"]))
    paths = artifacts.pinned_paths()
    for key, role in (("generator_model_path", "generator"), ("bloom_model_dir", "bloom_classifier")):
        ok = Path(data[key]).resolve() == paths[role]
        rows.append(_row("config", f"settings_{key}", "PASS" if ok else "FAIL", data[key], str(paths[role])))
    return rows


def check_artifacts() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    result = artifacts.verify()
    rows = []
    for role, art in result["artifacts"].items():
        bad = [f"{r['path']}: {r['status']}" for r in art["files"] if not r["passed"]]
        if not art["passed"] and art["extra_files"]:
            bad += [f"unexpected file: {f}" for f in art["extra_files"]]
        rows.append(_row("artifacts", f"{role}:{art['id']}", "PASS" if art["passed"] else "FAIL",
                         bad or f"{len(art['files'])} files verified (SHA-256)", art["path"],
                         f"extra files: {art['extra_files']}" if art["extra_files"] else ""))
    for key, r in result["config"].items():
        rows.append(_row("config", f"packaged_{key}", "PASS" if r["passed"] else "FAIL", r["status"], r["path"]))
    for key, r in result["datasets"].items():
        rows.append(_row("datasets", key, "PASS" if r["passed"] else "FAIL", r["status"], r["path"], r.get("note", "")))
    pointer = REPO_ROOT / "data" / "federated_local" / "active_bloom_model.json"
    rows.append(_row("config", "no_local_bloom_model_pointer", "FAIL" if pointer.is_file() else "PASS",
                     str(pointer) if pointer.is_file() else "absent", "absent",
                     "the pointer file overrides BLOOM_MODEL_DIR in FrameworkService._bloom_path()"))
    return rows, result


def check_resources(output_dir: Path) -> list[dict[str, Any]]:
    import psutil

    vm = psutil.virtual_memory()
    avail = vm.available / 2**30
    output_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(output_dir).free / 2**30
    return [
        _row("resources", "available_ram_gb", "WARN" if avail < RAM_WARN_GB else "PASS", round(avail, 2), f">= {RAM_WARN_GB}",
             f"total {vm.total / 2**30:.1f} GB; estimate from artifact sizes, not a measurement; "
             "below it latencies include paging"),
        _row("resources", "free_disk_gb_output_dir", "FAIL" if free < DISK_FAIL_GB else "WARN" if free < DISK_WARN_GB else "PASS",
             round(free, 2), f">= {DISK_WARN_GB} (fail < {DISK_FAIL_GB})", str(output_dir)),
        _row("resources", "cpu", "INFO", {"logical": psutil.cpu_count(), "physical": psutil.cpu_count(logical=False)}),
    ]


def check_shell_env() -> list[dict[str, Any]]:
    present = {**profiles.ignored_shell_settings(),
               **{k: os.environ[k] for k in ("CUDA_VISIBLE_DEVICES", "HF_HOME", "HF_HUB_CACHE") if k in os.environ}}
    return [_row("config", "shell_overrides_ignored", "INFO" if present else "PASS", present or "none",
                 note="application settings are removed from child processes and replaced by the profile")]


def run(profile: str = "production", *, allow_version_mismatch: bool = False, llama_cpu_test: bool = True,
        offline_test: bool = True, output_dir: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    from evaluation.cpu_benchmark import hardware

    strict = "WARN" if allow_version_mismatch else "FAIL"
    lock = artifacts.load_lock()
    rows: list[dict[str, Any]] = []
    rows += check_python(lock, strict)
    rows += check_packages(strict)
    rows += check_torch()
    art_rows, verification = check_artifacts()
    rows += art_rows
    rows += check_llama(lock, strict, llama_cpu_test and verification["artifacts"]["generator"]["passed"])
    if offline_test:
        rows += check_offline(profile)
    rows += check_resources(output_dir)
    rows += check_shell_env()
    env = hardware.static_environment()
    failed = [f"{r['group']}/{r['check']}" for r in rows if r["status"] == "FAIL"]
    return {"profile": profile, "checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "evaluation_root": str(REPO_ROOT), "allow_version_mismatch": allow_version_mismatch,
            "passed": not failed, "failed": failed, "warnings": [f"{r['group']}/{r['check']}" for r in rows if r["status"] == "WARN"],
            "checks": rows, "artifact_verification": verification,
            "hardware": env["hardware"], "os": env["os"], "python": env["python"], "power_plan": env.get("power_plan")}


def _print(result: dict[str, Any]) -> None:
    for r in result["checks"]:
        value = r["value"] if isinstance(r["value"], (str, int, float)) or r["value"] is None else json.dumps(r["value"], default=str)
        if isinstance(value, str) and len(value) > 160:
            value = value[:157] + "..."
        print(f"[{r['status']:4s}] {r['group']:9s} {r['check']}: {value}" + (f"  ({r['note']})" if r["note"] and r["status"] != "PASS" else ""))
    print()
    print(f"CPU: {result['hardware']['cpu_model']}; RAM {result['hardware']['total_ram_mb'] / 1024:.1f} GB; {result['power_plan'] or ''}")
    print("PREFLIGHT PASSED" if result["passed"] else "PREFLIGHT FAILED: " + ", ".join(result["failed"]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--profile", choices=sorted(profiles.PROFILES), default="production")
    ap.add_argument("--json", help="output file (default: results/preflight_<timestamp>.json)")
    ap.add_argument("--allow-version-mismatch", action="store_true",
                    help="report Python/package/llama.cpp build differences from the packaged reference as WARN instead of FAIL")
    ap.add_argument("--skip-llama-test", action="store_true", help="skip loading the GGUF for the CPU execution test")
    args = ap.parse_args()
    result = run(args.profile, allow_version_mismatch=args.allow_version_mismatch, llama_cpu_test=not args.skip_llama_test)
    _print(result)
    out = Path(args.json) if args.json else DEFAULT_OUTPUT / f"preflight_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(f"Written: {out}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
