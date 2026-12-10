"""CPU-only and offline enforcement for benchmark processes, and post-load CPU verification.

Everything here changes only the benchmark process's own environment; nothing is written to
.env, settings files or the user's CUDA installation.
"""
from __future__ import annotations

import ipaddress
import os
import socket
from typing import Any

# Applied before any ML import in --device cpu mode.
CPU_ENV = {
    "CUDA_VISIBLE_DEVICES": "",      # hides CUDA devices from PyTorch and CUDA builds of llama.cpp
    "HIP_VISIBLE_DEVICES": "",       # ROCm
    "GGML_VK_VISIBLE_DEVICES": "",   # Vulkan builds of llama.cpp
    "GENERATOR_GPU_LAYERS": "0",     # Settings.generator_gpu_layers (env overrides .env); production default is -1
}
OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
}

GPU_LIBRARY_MARKERS = (
    "nvcuda", "cudart", "cublas", "cudnn", "nvrtc", "ggml-cuda", "ggml_cuda",
    "vulkan-1", "ggml-vulkan", "amdhip", "hiprtc", "rocblas", "libcuda", "ggml-metal",
)


def apply_environment(device: str, data_dir: str | None, extra: dict[str, str] | None = None) -> dict[str, str]:
    """Set process-local environment variables; return what was applied.

    ``extra`` (configuration profile and pinned artifact paths) is applied before the CPU settings,
    so it can never re-enable GPU offload.
    """
    applied: dict[str, str] = {}
    env = dict(OFFLINE_ENV)
    env.update(extra or {})
    if device == "cpu":
        env.update(CPU_ENV)
    if data_dir:
        env["DATA_DIR"] = data_dir  # Settings.data_dir: keeps benchmark sessions out of data/web_sessions
    env["EDUGUARD_WARMUP_ON_STARTUP"] = "0"
    for key, value in env.items():
        os.environ[key] = value
        applied[key] = value
    return applied


_blocked: list[str] = []


def _is_loopback(host: Any) -> bool:
    try:
        return ipaddress.ip_address(str(host).split("%")[0]).is_loopback
    except ValueError:
        return str(host).lower() in {"localhost"}


def install_network_guard() -> list[str]:
    """Refuse outbound non-loopback connections from this process; returns the list of blocked hosts."""
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex

    def _check(address: Any) -> None:
        host = address[0] if isinstance(address, tuple) and address else address
        if isinstance(host, (bytes, bytearray)):
            host = host.decode(errors="replace")
        if not _is_loopback(host):
            _blocked.append(str(host))
            raise ConnectionRefusedError(f"cpu_benchmark offline guard blocked a network connection to {host!r}")

    def guarded_connect(self, address):  # type: ignore[no-untyped-def]
        if self.family in (socket.AF_INET, socket.AF_INET6):
            _check(address)
        return original_connect(self, address)

    def guarded_connect_ex(self, address):  # type: ignore[no-untyped-def]
        if self.family in (socket.AF_INET, socket.AF_INET6):
            _check(address)
        return original_connect_ex(self, address)

    socket.socket.connect = guarded_connect  # type: ignore[method-assign]
    socket.socket.connect_ex = guarded_connect_ex  # type: ignore[method-assign]
    return _blocked


def blocked_connections() -> list[str]:
    return list(_blocked)


def loaded_gpu_libraries(pid: int | None = None) -> dict[str, Any]:
    import psutil

    try:
        maps = psutil.Process(pid or os.getpid()).memory_maps(grouped=True)
    except (psutil.Error, NotImplementedError) as exc:
        return {"libraries": None, "na_reason": f"memory_maps unavailable: {exc}"}
    hits = sorted({os.path.basename(str(m.path)) for m in maps
                   if any(marker in os.path.basename(str(m.path)).lower() for marker in GPU_LIBRARY_MARKERS)})
    return {"libraries": hits}


def _check(name: str, value: Any, passed: bool | None, note: str = "", required: bool = True) -> dict[str, Any]:
    return {"check": name, "value": value, "passed": passed, "required": required, "note": note}


def torch_checks(device_mode: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    try:
        import torch
    except Exception as exc:
        return [_check("torch_import", str(exc), None, "PyTorch not importable", required=False)]
    out.append(_check("torch_version", torch.__version__, None, required=False))
    out.append(_check("torch_build_cuda", torch.version.cuda, None,
                      "CUDA toolkit version the wheel was built with (None = CPU-only wheel)", required=False))
    avail = bool(torch.cuda.is_available())
    out.append(_check("torch_cuda_available_in_process", avail, (not avail) if device_mode == "cpu" else None,
                      "must be False in CPU mode"))
    try:
        initialized = bool(torch.cuda.is_initialized())
    except Exception:
        initialized = False
    out.append(_check("torch_cuda_initialized", initialized, (not initialized) if device_mode == "cpu" else None,
                      "CUDA context never created"))
    out.append(_check("torch_num_threads", torch.get_num_threads(), None, required=False))
    return out


def module_device_check(name: str, module: Any, device_mode: str) -> list[dict[str, Any]]:
    if module is None:
        return [_check(f"{name}_loaded", False, False, "model object not available for inspection")]
    try:
        devices = sorted({str(p.device) for p in module.parameters()})
        dtypes = sorted({str(p.dtype).replace("torch.", "") for p in module.parameters()})
    except Exception as exc:
        return [_check(f"{name}_parameter_devices", None, None, f"could not inspect parameters: {exc}")]
    on_cpu = devices == ["cpu"]
    return [
        _check(f"{name}_parameter_devices", devices, on_cpu if device_mode == "cpu" else None, "all parameters on cpu"),
        _check(f"{name}_parameter_dtypes", dtypes, None, required=False),
    ]


def llama_checks(name: str, llm: Any, requested_layers: Any, device_mode: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    try:
        import llama_cpp

        supports = bool(llama_cpp.llama_supports_gpu_offload())
        out.append(_check("llama_cpp_version", getattr(llama_cpp, "__version__", "?"), None, required=False))
        out.append(_check("llama_cpp_build_supports_gpu_offload", supports, None,
                          "False = this llama.cpp build can only execute on the CPU", required=False))
        info = llama_cpp.llama_print_system_info()
        out.append(_check("llama_cpp_system_info", info.decode() if isinstance(info, bytes) else str(info), None, required=False))
    except Exception as exc:
        supports = None
        out.append(_check("llama_cpp_build_supports_gpu_offload", None, None, f"query failed: {exc}"))
    out.append(_check(f"{name}_n_gpu_layers_requested", requested_layers,
                      (int(requested_layers) == 0) if device_mode == "cpu" else None,
                      "value passed to Llama(n_gpu_layers=...)"))
    effective = None
    try:
        inner = getattr(llm, "_wrapped", llm)
        effective = int(inner.model_params.n_gpu_layers)
    except Exception as exc:
        out.append(_check(f"{name}_n_gpu_layers_effective", None, None, f"could not read model_params: {exc}"))
    else:
        cpu_only = effective == 0 or supports is False
        out.append(_check(f"{name}_n_gpu_layers_effective", effective, cpu_only if device_mode == "cpu" else None,
                          "llama_model_params.n_gpu_layers of the loaded model"))
    return out


def summarize_verification(checks: list[dict[str, Any]], device_mode: str) -> dict[str, Any]:
    required = [c for c in checks if c.get("required") and c.get("passed") is not None]
    failed = [c["check"] for c in required if c["passed"] is False]
    if device_mode != "cpu":
        status = "not_enforced"
    elif failed:
        status = "not_verified"
    elif not required:
        status = "not_verified"
        failed = ["no verifiable CPU checks were available"]
    else:
        status = "verified_cpu"
    return {"status": status, "failed_checks": failed, "checks": checks}
