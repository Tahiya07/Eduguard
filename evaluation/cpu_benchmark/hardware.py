"""Environment metadata (hardware, OS, packages, settings) and model-artifact integrity hashes."""
from __future__ import annotations

import importlib
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import psutil

from .inputs import REPO_ROOT, sha256_file

PACKAGES = ("torch", "transformers", "peft", "llama_cpp", "faiss", "numpy", "psutil", "fastapi", "uvicorn",
            "pydantic", "pydantic_settings", "httpx", "tokenizers", "safetensors")

# Besides every pinned model file in artifacts.lock.json: files whose bytes must not change during a run.
OTHER_INTEGRITY_PATHS = (
    ".env",
    "backend/config.py",
    "data/access_control.json",
    "data/federated_local/confirmed_labels.jsonl",
    "data/federated_local/active_bloom_model.json",
)


def integrity_paths() -> list[str]:
    from .artifacts import load_lock

    lock = load_lock()
    paths = [e["path"] for art in lock["artifacts"].values() for e in art["files"]]
    return paths + [p for p in OTHER_INTEGRITY_PATHS if p not in paths]


def _cpu_model() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    if sys.platform == "darwin":
        try:
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except Exception:
            pass
    return platform.processor() or "unknown"


def _gpu_adapters() -> dict[str, Any]:
    """Informational only: a GPU being present says nothing about whether inference used it."""
    out: dict[str, Any] = {"nvidia_smi_on_path": bool(shutil.which("nvidia-smi"))}
    if sys.platform == "win32":
        try:
            res = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name }"],
                                 capture_output=True, text=True, timeout=30)
            out["display_adapters"] = [l.strip() for l in res.stdout.splitlines() if l.strip()]
        except Exception as exc:
            out["display_adapters_na_reason"] = str(exc)
    return out


def _git() -> dict[str, Any]:
    def run(*args: str) -> str | None:
        try:
            res = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=30)
            return res.stdout.strip() if res.returncode == 0 else None
        except Exception:
            return None

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain", "--untracked-files=no")
    return {"commit": commit, "tracked_changes": None if status is None else bool(status)}


def package_versions() -> dict[str, str]:
    out = {}
    for name in PACKAGES:
        try:
            out[name] = str(getattr(importlib.import_module(name), "__version__", "unknown"))
        except Exception as exc:
            out[name] = f"not importable ({type(exc).__name__})"
    return out


def static_environment() -> dict[str, Any]:
    vm = psutil.virtual_memory()
    freq = None
    try:
        f = psutil.cpu_freq()
        freq = {"current_mhz": f.current, "max_mhz": f.max} if f else None
    except Exception:
        pass
    return {
        "collected_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": {
            "cpu_model": _cpu_model(),
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(logical=True),
            "cpu_freq": freq,
            "total_ram_mb": round(vm.total / 2**20, 1),
            "available_ram_mb_at_start": round(vm.available / 2**20, 1),
            "gpu": _gpu_adapters(),
        },
        "os": {"platform": platform.platform(), "system": platform.system(), "release": platform.release(),
               "machine": platform.machine()},
        "python": {"version": sys.version, "executable": sys.executable},
        "power_plan": _power_plan(),
        "git": _git(),
    }


def _power_plan() -> str | None:
    """Active Windows power scheme; CPU-bound timings depend on it."""
    if sys.platform != "win32":
        return None
    try:
        res = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True, timeout=15)
        return res.stdout.strip() or None
    except Exception:
        return None


def settings_snapshot() -> dict[str, Any]:
    """Effective application settings in the benchmark process (no secrets are part of Settings)."""
    from backend.config import ROOT, settings

    keys = ("generator_model_path", "generator_gpu_layers", "generator_threads", "generator_batch_threads",
            "generator_context_tokens", "generator_prompt_cache_mb", "generator_answer_tokens",
            "generator_summary_tokens", "generator_rewrite_tokens", "generator_section_summary_tokens",
            "generator_summary_repeat_penalty", "generator_summary_sectioned_min_chars",
            "generator_rewrite_lora_scale", "bloom_model_size", "bloom_use_quantized", "bloom_model_dir",
            "retrieval_encoder", "offline_mode", "bloom_gate_threshold", "notes_min_relevance")
    snap = {k: getattr(settings, k, None) for k in keys}
    snap["app_root"] = str(ROOT)
    snap["data_dir"] = str(settings.data_dir)
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in snap.items()}


def artifact_hashes(with_sha: bool = True) -> dict[str, Any]:
    out = {}
    for rel in integrity_paths():
        p = REPO_ROOT / rel
        if not p.is_file():
            out[rel] = {"exists": False}
            continue
        st = p.stat()
        rec: dict[str, Any] = {"exists": True, "bytes": st.st_size, "mtime_ns": st.st_mtime_ns}
        if with_sha:
            rec["sha256"] = sha256_file(p)
        out[rel] = rec
    return out


def compare_integrity(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    changed = []
    for rel, rec in before.items():
        other = after.get(rel, {})
        fields = ("exists", "bytes", "mtime_ns", "sha256") if "sha256" in rec else ("exists", "bytes", "mtime_ns")
        if any(rec.get(f) != other.get(f) for f in fields):
            changed.append(rel)
    missing = [rel for rel, rec in after.items() if not rec.get("exists") and before.get(rel, {}).get("exists")]
    return {"unchanged": not changed, "changed_files": changed, "missing_files": missing,
            "method": "SHA-256 + size + mtime" if any("sha256" in r for r in before.values()) else "size + mtime"}


def runtime_environment() -> dict[str, Any]:
    """Collected inside a worker after the CPU environment is applied."""
    from .profiles import PRODUCTION

    env_keys = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "GGML_VK_VISIBLE_DEVICES", "GENERATOR_GPU_LAYERS",
                "GENERATOR_MODEL_PATH", "BLOOM_MODEL_DIR", *PRODUCTION, "HF_HOME", "HF_HUB_CACHE",
                "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    return {"packages": package_versions(),
            "env": {k: os.environ.get(k) for k in env_keys},
            "settings": settings_snapshot()}
