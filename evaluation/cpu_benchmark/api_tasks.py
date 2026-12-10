"""Optional integrated benchmark against an already running local EduGuard API server.

Uses only routes defined in backend/main.py and the normal /auth/session login with access codes
supplied through environment variables. Nothing is set up, reset or bypassed: when credentials
are missing or rejected the task is recorded as skipped with the reason. Server memory and CPU
are sampled from the server process; client latency includes HTTP, JSON, auth and FastAPI dispatch.
"""
from __future__ import annotations

import atexit
import os
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from . import device_guard
from .inputs import Item, qa_notes_document
from .measure import ProcessMonitor, describe, lifetime_peak_rss_mb, measured, memory_snapshot

CREDENTIAL_ENV = {"teacher": "EDUGUARD_BENCH_TEACHER_CODE", "student": "EDUGUARD_BENCH_STUDENT_CODE"}

OPS: dict[str, dict[str, Any]] = {
    "bloom_classification": {"role": "teacher", "route": "/bloom/classify", "needs_bloom": True,
                             "body": lambda p: {"question": p["question"]}},
    "bloom_transformation": {"role": "teacher", "route": "/teacher/exam/target-rewrite", "needs_bloom": True,
                             "needs_generator": True,
                             "body": lambda p: {"question": p["question"], "target_level": p["target_level"]}},
    "summarization": {"role": "student", "route": "/summarize", "needs_generator": True,
                      "body": lambda p: {"question": p["source_text"], "scope": "public", "top_k": 4}},
    "academic_qa": {"role": "student", "route": "/qa", "needs_generator": True, "needs_notes": True,
                    "body": lambda p: {"question": p["question"], "scope": "public", "top_k": 4}},
}


def _skip(record: dict[str, Any], reason: str) -> int:
    record["skipped"] = True
    record["skip_reason"] = reason
    print(f"[{record['task']}] skipped: {reason}", flush=True)
    return 0


def _server_process(port: int) -> Any:
    import psutil

    try:
        for conn in psutil.net_connections(kind="tcp"):
            if conn.laddr and conn.laddr.port == port and conn.status == psutil.CONN_LISTEN and conn.pid:
                return psutil.Process(conn.pid)
    except (psutil.AccessDenied, psutil.Error):
        return None
    return None


def _server_verification(proc: Any, device_mode: str) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    env: dict[str, str] = {}
    try:
        env = proc.environ()
    except Exception as exc:
        checks.append({"check": "server_environment_readable", "value": False, "passed": None, "required": False,
                       "note": f"cannot read server environment: {exc}"})
    layers = env.get("GENERATOR_GPU_LAYERS")
    cuda = env.get("CUDA_VISIBLE_DEVICES")
    checks.append({"check": "server_env_GENERATOR_GPU_LAYERS", "value": layers, "passed": None, "required": False,
                   "note": "unset = .env or default (-1: offload all layers if the llama.cpp build supports a GPU)"})
    checks.append({"check": "server_env_CUDA_VISIBLE_DEVICES", "value": cuda, "passed": None, "required": False})
    same_python = False
    try:
        same_python = os.path.normcase(proc.exe()) == os.path.normcase(sys.executable)
    except Exception:
        pass
    checks.append({"check": "server_uses_benchmark_python", "value": same_python, "passed": None, "required": False,
                   "note": "True = same interpreter, so the same torch and llama.cpp builds"})
    supports = None
    if same_python:
        try:
            import llama_cpp

            supports = bool(llama_cpp.llama_supports_gpu_offload())
        except Exception:
            supports = None
        try:
            import torch

            torch_cuda_build = torch.version.cuda
        except Exception:
            torch_cuda_build = "unknown"
        checks.append({"check": "llama_cpp_build_supports_gpu_offload", "value": supports, "passed": None,
                       "required": False})
        checks.append({"check": "torch_build_cuda", "value": torch_cuda_build, "passed": None, "required": False})
        generator_cpu = supports is False or layers == "0"
        torch_cpu = torch_cuda_build is None or cuda == ""
        checks.append({"check": "server_generator_cannot_offload", "value": generator_cpu,
                       "passed": generator_cpu if device_mode == "cpu" else None, "required": True,
                       "note": "CPU-only llama.cpp build, or GENERATOR_GPU_LAYERS=0 in the server environment"})
        checks.append({"check": "server_torch_cannot_use_cuda", "value": torch_cpu,
                       "passed": torch_cpu if device_mode == "cpu" else None, "required": True,
                       "note": "CPU-only torch wheel, or CUDA_VISIBLE_DEVICES='' in the server environment"})
    elif (packaged := _packaged_backend_builds(proc)) is not None:
        checks.append({"check": "server_is_packaged_backend", "value": packaged, "passed": None, "required": False,
                       "note": "frozen EduGuardBackend.exe; builds identified from its _internal folder"})
        generator_cpu = packaged["llama_cpp_libraries_match_lock"] or layers == "0"
        torch_cpu = packaged["torch_wheel"].endswith("+cpu") or cuda == ""
        checks.append({"check": "server_generator_cannot_offload", "value": generator_cpu,
                       "passed": generator_cpu if device_mode == "cpu" else None, "required": True,
                       "note": "llama.cpp DLLs identical to the packaged CPU-only build, or GENERATOR_GPU_LAYERS=0"})
        checks.append({"check": "server_torch_cannot_use_cuda", "value": torch_cpu,
                       "passed": torch_cpu if device_mode == "cpu" else None, "required": True,
                       "note": "packaged CPU torch wheel, or CUDA_VISIBLE_DEVICES='' in the server environment"})
    else:
        checks.append({"check": "server_backend_build_known", "value": False, "passed": False if device_mode == "cpu" else None,
                       "required": True, "note": "server runs another interpreter; its llama.cpp/torch builds cannot be inspected"})
    libs = device_guard.loaded_gpu_libraries(proc.pid)
    checks.append({"check": "server_gpu_runtime_libraries_loaded", "value": libs.get("libraries"),
                   "passed": (not libs["libraries"]) if (device_mode == "cpu" and libs.get("libraries") is not None) else None,
                   "required": libs.get("libraries") is not None, "note": libs.get("na_reason", "")})
    return device_guard.summarize_verification(checks, device_mode)


def _packaged_backend_builds(proc: Any) -> dict[str, Any] | None:
    from .artifacts import load_lock, sha256_file

    try:
        internal = Path(proc.exe()).parent / "_internal"
    except Exception:
        return None
    lib = internal / "llama_cpp" / "lib"
    if not lib.is_dir():
        return None
    expected = load_lock()["runtime"].get("llama_cpp_libraries", {})
    actual = {p.name: sha256_file(p) for p in sorted(lib.glob("*.dll"))}
    torch_info = sorted(p.name for p in internal.glob("torch-*.dist-info"))
    return {"internal_dir": str(internal), "llama_cpp_libraries_match_lock": bool(expected) and actual == expected,
            "torch_wheel": torch_info[0][len("torch-"):-len(".dist-info")] if torch_info else "unknown"}


def _server_artifact_checks(proc: Any) -> list[dict[str, Any]]:
    """Identity of the files the server process uses, compared with artifacts.lock.json.

    The generator is the GGUF the server has memory-mapped (else its configured path); the classifier and
    encoder are the folders its environment points to, resolved like backend.config does (EDUGUARD_ROOT,
    else the server's working directory). Any check that is not positively passed stops the run.
    """
    from . import artifacts

    lock = artifacts.load_lock()
    if proc is None:
        return [{"check": "server_process_found", "value": None, "passed": False,
                 "note": "listening process not found; the server's model files cannot be identified"}]
    try:
        env = proc.environ()
    except Exception:
        env = {}
    try:
        cwd: Path | None = Path(proc.cwd())
    except Exception:
        cwd = None
    root = Path(env["EDUGUARD_ROOT"]) if env.get("EDUGUARD_ROOT") else cwd

    def resolve(value: str | None) -> Path | None:
        if not value:
            return None
        p = Path(value)
        return p if p.is_absolute() else (root / p if root else None)

    try:
        mapped = sorted({str(m.path) for m in proc.memory_maps(grouped=True) if str(m.path).lower().endswith(".gguf")})
    except Exception:
        mapped = []
    gen = Path(mapped[0]) if len(mapped) == 1 else resolve(env.get("GENERATOR_MODEL_PATH"))
    clf = resolve(env.get("BLOOM_MODEL_DIR"))
    enc = root / "models" / "bge-small" if root and env.get("RETRIEVAL_ENCODER", "bge-small") == "bge-small" else None
    pointer = root / "data" / "federated_local" / "active_bloom_model.json" if root else None
    rows: list[dict[str, Any]] = [{"check": "server_mapped_gguf_files", "value": mapped, "passed": len(mapped) <= 1,
                                   "note": "more than one GGUF means a second (blended rewrite) model is loaded"}]
    if pointer is not None and pointer.is_file():
        rows.append({"check": "server_no_local_bloom_model_pointer", "value": str(pointer), "passed": False,
                     "note": "the pointer overrides BLOOM_MODEL_DIR; the classifier identity cannot be established"})
    for role, base in (("generator", gen), ("bloom_classifier", clf), ("retrieval_encoder", enc)):
        art = lock["artifacts"][role]
        if base is None:
            rows.append({"check": f"server_{role}_identity", "value": None, "passed": False,
                         "note": "server configuration does not reveal this path"})
            continue
        bad = []
        for e in art["files"]:
            p = base if art["kind"] == "file" else base / Path(e["path"]).relative_to(art["path"])
            if not p.is_file() or p.stat().st_size != e["bytes"] or artifacts.sha256_file(p) != e["sha256"]:
                bad.append(str(p))
        rows.append({"check": f"server_{role}_identity", "value": str(base), "passed": not bad,
                     "note": f"{len(art['files'])} files compared with the lock" + (f"; mismatched: {bad}" if bad else "")})
    return rows


def run_api_task(args: Any, record: dict[str, Any], selection: dict[str, Any]) -> int:
    import httpx

    op_name = args.task[len("api_"):]
    op = OPS[op_name]
    parsed = urlparse(args.api_url)
    host, port = parsed.hostname or "", parsed.port or (443 if parsed.scheme == "https" else 80)
    record["api"] = {"url": f"{parsed.scheme}://{host}:{port}", "route": op["route"], "role": op["role"]}
    if not device_guard._is_loopback(host):
        return _skip(record, "API benchmark only targets a server on this machine (loopback address)")
    code = os.environ.get(CREDENTIAL_ENV[op["role"]], "")
    if not code:
        return _skip(record, f"no {op['role']} access code provided (set {CREDENTIAL_ENV[op['role']]}); "
                             "authentication prevents this test")

    client = httpx.Client(base_url=record["api"]["url"], timeout=args.api_timeout, trust_env=False)
    try:
        health = client.get("/health")
        health.raise_for_status()
    except Exception as exc:
        return _skip(record, f"server not reachable at {record['api']['url']}: {type(exc).__name__}")
    record["api"]["health_initial"] = health.json()

    proc = _server_process(port)
    monitor = None
    if proc is None:
        record["api"]["server_pid"] = None
        record["api"]["server_metrics_na_reason"] = "listening process not found or not accessible"
    else:
        record["api"]["server_pid"] = proc.pid
        record["memory"]["server_baseline"] = memory_snapshot(proc)
        record["cpu_verification"] = _server_verification(proc, args.device)
    record["artifact_checks"] = _server_artifact_checks(proc)
    failed = [c["check"] for c in record["artifact_checks"] if not c["passed"]]
    if failed:
        record["errors"].append({"task": record["task"], "where": "server_artifacts", "item_id": None,
                                 "error_type": "ArtifactError", "traceback": "",
                                 "message": f"server is not verifiably running the pinned deployed artifacts: {failed}"})
        return 3
    if proc is not None:
        monitor = ProcessMonitor(proc.pid, args.sample_interval, args.uss_interval)
        atexit.register(monitor.close)

    login = client.post("/auth/session", json={"role": op["role"], "access_code": code})
    if login.status_code != 200:
        return _skip(record, f"/auth/session returned HTTP {login.status_code}; authentication prevents this test")
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

    if op.get("needs_generator"):
        t0 = time.perf_counter()
        state = health.json().get("models")
        while state not in ("ready", "failed") and time.perf_counter() - t0 < args.api_timeout:
            time.sleep(2)
            state = client.get("/health").json().get("models")
        record["api"]["generator_wait_s"] = round(time.perf_counter() - t0, 3)
        record["api"]["generator_state"] = state
        if state != "ready":
            return _skip(record, f"server generator warmup state is {state!r}; cannot benchmark generation")

    if op.get("needs_bloom"):
        with measured(proc, monitor) if proc else _null() as m:
            r = client.post("/models/load-bloom", headers=headers)
        record["load_stages"].append({"stage": "POST /models/load-bloom", "latency_s": m.get("latency_s"),
                                      "http_status": r.status_code, "peak_rss_mb_sampled": m.get("peak_rss_mb_sampled"),
                                      "note": "near zero if the server had already loaded the classifier"})

    indexed = False
    if op.get("needs_notes"):
        docs = client.get("/documents", params={"scope": "public"}, headers=headers)
        existing = (docs.json() or {}).get("documents", []) if docs.status_code == 200 else None
        if not args.api_allow_workspace_writes:
            return _skip(record, "API QA indexes notes into the student's persistent workspace; "
                                 "pass --api-allow-workspace-writes to permit it")
        if existing is None or existing:
            return _skip(record, "student public workspace is not empty; API QA would mix in the user's own notes "
                                 "and clearing afterwards would delete them")
        text, _ = qa_notes_document()
        with measured(proc, monitor) if proc else _null() as m:
            r = client.post("/documents/index", headers=headers, json={"text": text, "name": "qa_benchmark_notes",
                                                                     "scope": "public", "content_type": "study_material"})
        record["load_stages"].append({"stage": "POST /documents/index", "latency_s": m.get("latency_s"),
                                      "http_status": r.status_code})
        if r.status_code != 200:
            return _skip(record, f"indexing benchmark notes failed with HTTP {r.status_code}")
        indexed = True

    try:
        for phase in ("warmup", "measured"):
            for idx, item in enumerate(selection[phase]):
                _request(client, headers, op, proc, monitor, record, phase, idx, item)
    finally:
        if indexed:
            r = client.post("/documents/clear", params={"scope": "public"}, headers=headers)
            record["api"]["cleanup_http_status"] = r.status_code

    if proc is not None:
        record["memory"]["server_end"] = memory_snapshot(proc)
        peak, how = lifetime_peak_rss_mb(proc)
        record["memory"]["server_lifetime_peak_rss_mb"] = peak
        record["memory"]["server_lifetime_peak_rss_method"] = how
    ok = [r["latency_s"] for r in record["requests"] if r["phase"] == "measured" and r["status"] == "ok"]
    record["latency_measured_ok"] = describe(ok)
    record["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return 0


class _null:
    """Stand-in for measured() when the server process is not accessible: wall time only."""

    def __enter__(self) -> dict[str, Any]:
        self.m: dict[str, Any] = {}
        self.t0 = time.perf_counter()
        return self.m

    def __exit__(self, *exc: Any) -> None:
        self.m["latency_s"] = time.perf_counter() - self.t0
        self.m["server_metrics_na_reason"] = "server process not accessible"


def _safe_detail(response: Any) -> str:
    """Error detail without echoed request text (FastAPI 422 bodies include the submitted input)."""
    try:
        detail = response.json().get("detail")
    except Exception:
        return f"HTTP {response.status_code} (non-JSON body)"
    if isinstance(detail, list):
        return "; ".join(f"{'.'.join(map(str, d.get('loc', [])))}: {d.get('type')}" for d in detail if isinstance(d, dict))[:300]
    return str(detail)[:300]


def _request(client: Any, headers: dict[str, str], op: dict[str, Any], proc: Any, monitor: Any,
             record: dict[str, Any], phase: str, idx: int, item: Item) -> None:
    status, detail, body = "ok", None, {}
    with measured(proc, monitor) if proc else _null() as m:
        try:
            r = client.post(op["route"], headers=headers, json=op["body"](item.payload))
            code = r.status_code
            if code == 200:
                body = r.json()
            else:
                status = "rejected" if code in (400, 422) else "error"
                detail = _safe_detail(r)
        except Exception as exc:
            code, status, detail = None, "error", f"{type(exc).__name__}: {exc}"[:300]
    row: dict[str, Any] = {"phase": phase, "index": idx, "item_id": item.item_id, "status": status, "http_status": code,
                           "latency_s": m["latency_s"],
                           "server_peak_rss_mb_sampled": m.get("peak_rss_mb_sampled"),
                           "server_peak_uss_mb_sampled": m.get("peak_uss_mb_sampled"),
                           "server_process_cpu_util_pct": m.get("process_cpu_util_pct"),
                           "server_process_cpu_time_s": m.get("process_cpu_time_s"),
                           "system_cpu_util_pct_mean": m.get("system_cpu_util_pct_mean")}
    md = body.get("metadata") or {}
    for key in ("attempts", "generator", "verified_level", "level", "accepted"):
        if key in body:
            row[key] = body[key]
    for key in ("finish_reason", "not_in_notes", "task_mode"):
        if key in md:
            row[key] = md[key]
    if detail:
        record["errors"].append({"task": record["task"], "where": f"{phase}:request", "item_id": item.item_id,
                                 "error_type": f"HTTP {code}", "message": detail, "traceback": ""})
    record["requests"].append(row)
    print(f"[{record['task']}] {phase} {idx + 1} {status} {m['latency_s']:.3f}s", flush=True)
