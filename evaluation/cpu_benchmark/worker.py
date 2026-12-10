"""Run one benchmark task in a fresh process (invoked by run_benchmark.py).

A fresh process per task gives each operation its own memory baseline, so one model's memory is
never attributed to another. The CPU/offline environment is applied before any ML import.
"""
from __future__ import annotations

import argparse
import atexit
import json
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.cpu_benchmark import device_guard  # noqa: E402  (stdlib-only at import time)

ARTIFACT_EXIT = 3  # pinned artifact or configuration identity could not be established; the run stops


def _error(record: dict[str, Any], where: str, exc: BaseException, item_id: str | None = None) -> dict[str, Any]:
    entry = {"task": record["task"], "where": where, "item_id": item_id, "error_type": type(exc).__name__,
             "message": str(exc)[:500], "traceback": traceback.format_exc(limit=12)}
    record["errors"].append(entry)
    return entry


def _write(record: dict[str, Any], run_dir: Path) -> Path:
    out = run_dir / "raw" / f"{record['task']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--device", choices=("cpu", "production"), default="cpu")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--sample-interval", type=float, default=0.1)
    ap.add_argument("--uss-interval", type=float, default=1.0)
    ap.add_argument("--keep-workspace", action="store_true")
    ap.add_argument("--api-url", default="http://127.0.0.1:8000")
    ap.add_argument("--api-allow-workspace-writes", action="store_true")
    ap.add_argument("--api-timeout", type=float, default=1800.0)
    ap.add_argument("--profile", default="production")
    ap.add_argument("--artifact-snapshot", help="JSON of size/mtime per pinned file, written after SHA-256 verification")
    args = ap.parse_args()

    from evaluation.cpu_benchmark import artifacts, profiles

    run_dir = Path(args.run_dir).resolve()
    is_api = args.task.startswith("api_")
    ws_dir = run_dir / "_workspace" / args.task
    extra = {**profiles.PROFILES[args.profile]["env"], **artifacts.pinned_env(),
             # An empty cache: no Hugging Face cache copy can stand in for a pinned model.
             "HF_HOME": str(run_dir / "_workspace" / "_no_hf_cache"),
             "HF_HUB_CACHE": str(run_dir / "_workspace" / "_no_hf_cache" / "hub")}
    applied = device_guard.apply_environment(args.device, None if is_api else str(ws_dir), extra)
    device_guard.install_network_guard()

    import psutil

    from evaluation.cpu_benchmark import hardware, inputs
    from evaluation.cpu_benchmark.measure import (describe, lifetime_peak_rss_mb, mapped_file_resident_mb,
                                                  measured, memory_snapshot)

    proc = psutil.Process()
    record: dict[str, Any] = {
        "task": args.task, "mode": "api" if is_api else "direct", "device_mode": args.device,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "pid": proc.pid,
        "protocol": {"warmup": args.warmup, "runs": args.runs, "sample_interval_s": args.sample_interval,
                     "uss_sample_interval_s": args.uss_interval},
        "env_applied": applied, "errors": [], "load_stages": [], "requests": [], "memory": {}, "static": {},
        "profile": args.profile, "artifact_checks": [],
    }
    record["memory"]["baseline"] = memory_snapshot(proc)
    if args.artifact_snapshot and not is_api:
        try:
            artifacts.check_snapshot(REPO_ROOT, json.loads(Path(args.artifact_snapshot).read_text(encoding="utf-8")))
        except Exception as exc:
            _error(record, "artifact_snapshot", exc)
            _write(record, run_dir)
            return ARTIFACT_EXIT

    try:
        selection = inputs.select(args.task, args.warmup, args.runs)
    except Exception as exc:
        _error(record, "input_selection", exc)
        _write(record, run_dir)
        return 1
    record["inputs"] = {"dataset": selection["dataset"], "pool_size": selection["pool_size"],
                        "repeated_inputs": selection["repeated_inputs"]}

    if is_api:
        from evaluation.cpu_benchmark.api_tasks import run_api_task

        rc = run_api_task(args, record, selection)
        _write(record, run_dir)
        return rc

    from evaluation.cpu_benchmark.measure import ProcessMonitor
    from evaluation.cpu_benchmark.tasks import TASKS

    monitor = ProcessMonitor(proc.pid, args.sample_interval, args.uss_interval)
    atexit.register(monitor.close)
    record["protocol"]["sampling"] = ("RSS, USS and system CPU sampled by a separate monitor process "
                                      f"(pid {monitor.pid}); request-boundary snapshots taken outside timed regions")
    if not monitor.alive:
        _error(record, "monitor", RuntimeError("monitor process produced no samples; peaks fall back to "
                                               "before/after snapshots only"))
        monitor = None

    # ---- import overhead -----------------------------------------------------------------------
    try:
        with measured(proc, monitor) as m:
            import backend.service as service_module

            service_module._ensure_ml_imports()
        record["import"] = {"latency_s": m["latency_s"], "peak_rss_mb_sampled": m["peak_rss_mb_sampled"],
                            "mem_after": m["mem_after"]}
    except Exception as exc:
        _error(record, "import", exc)
        _write(record, run_dir)
        return 1
    record["memory"]["after_import"] = memory_snapshot(proc)

    record["configuration_checks"] = profiles.check_effective_settings(args.profile)
    wrong = [c for c in record["configuration_checks"] if not c["passed"]]
    if wrong:
        _error(record, "configuration", RuntimeError("effective settings differ from profile "
                                                     f"{args.profile}: {[(c['check'], c['value']) for c in wrong]}"))
        _write(record, run_dir)
        return ARTIFACT_EXIT

    task = TASKS[args.task](args.device, selection)
    record["models"] = task.models

    # ---- model loading (production loaders) ---------------------------------------------------
    for stage, fn in task.load_stages():
        try:
            with measured(proc, monitor) as m:
                info = fn()
            record["load_stages"].append({"stage": stage, "latency_s": m["latency_s"],
                                          "peak_rss_mb_sampled": m["peak_rss_mb_sampled"],
                                          "peak_uss_mb_sampled": m["peak_uss_mb_sampled"],
                                          "mem_after": m["mem_after"], "info": info})
        except Exception as exc:
            _error(record, f"load:{stage}", exc)
            record["static"] = task.static
            record["artifact_checks"] = task.artifact_checks
            _write(record, run_dir)
            return ARTIFACT_EXIT if isinstance(exc, artifacts.ArtifactError) else 1
    record["artifact_checks"] = task.artifact_checks
    record["memory"]["after_load"] = memory_snapshot(proc)
    if task.uses_generator:
        record["memory"]["gguf_mapped_resident_after_load"] = mapped_file_resident_mb((".gguf",), proc)

    # ---- CPU verification ---------------------------------------------------------------------
    try:
        record["cpu_verification"] = task.verify()
    except Exception as exc:
        _error(record, "cpu_verification", exc)
        record["cpu_verification"] = {"status": "not_verified", "failed_checks": [f"verification error: {exc}"], "checks": []}
    try:
        record["runtime_environment"] = hardware.runtime_environment()
    except Exception as exc:
        _error(record, "runtime_environment", exc)

    # ---- requests -----------------------------------------------------------------------------
    for phase in ("warmup", "measured"):
        for idx, item in enumerate(selection[phase]):
            task.begin_request()
            status, meta = "ok", {}
            with measured(proc, monitor) as m:
                try:
                    meta = task.run(item) or {}
                except ValueError as exc:  # production input validation (an HTTP 400 in the API)
                    status = "rejected"
                    _error(record, f"{phase}:request", exc, item.item_id)
                except Exception as exc:
                    status = "error"
                    _error(record, f"{phase}:request", exc, item.item_id)
            row: dict[str, Any] = {
                "phase": phase, "index": idx, "item_id": item.item_id, "status": status,
                "latency_s": m["latency_s"], "peak_rss_mb_sampled": m["peak_rss_mb_sampled"],
                "peak_uss_mb_sampled": m["peak_uss_mb_sampled"], "rss_before_mb": m["mem_before"].get("rss_mb"),
                "rss_after_mb": m["mem_after"].get("rss_mb"), "uss_after_mb": m["mem_after"].get("uss_mb"),
                "process_cpu_time_s": m["process_cpu_time_s"], "process_cpu_util_pct": m.get("process_cpu_util_pct"),
                "process_cpu_util_pct_of_machine": m.get("process_cpu_util_pct_of_machine"),
                "system_cpu_util_pct_mean": m.get("system_cpu_util_pct_mean"), "rss_samples": m["rss_samples"],
                "uss_samples": m["uss_samples"], "uss_read_s_mean": m["uss_read_s_mean"],
                "page_faults": m["page_faults"], "system_available_mb_min_edge": m["system_available_mb_min_edge"],
            }
            if status == "ok":
                meta["latency_s"] = m["latency_s"]
                try:
                    task.after(item, meta)
                except Exception as exc:
                    _error(record, f"{phase}:post_processing", exc, item.item_id)
                if meta.get("failed_subops"):
                    status = row["status"] = "partial"
            elif task.recorder is not None:
                task.recorder.drain()
            meta.pop("latency_s", None)
            row.update(meta)
            record["requests"].append(row)
            print(f"[{args.task}] {phase} {idx + 1}/{len(selection[phase])} {status} {m['latency_s']:.3f}s", flush=True)

    # ---- end-of-run state ---------------------------------------------------------------------
    record["memory"]["end"] = memory_snapshot(proc)
    peak, how = lifetime_peak_rss_mb(proc)
    record["memory"]["lifetime_peak_rss_mb"] = peak
    record["memory"]["lifetime_peak_rss_method"] = how
    if task.uses_generator:
        record["memory"]["gguf_mapped_resident_end"] = mapped_file_resident_mb((".gguf",), proc)
    record["static"] = task.static
    record["blocked_network_connections"] = device_guard.blocked_connections()
    measured_ok = [r["latency_s"] for r in record["requests"] if r["phase"] == "measured" and r["status"] == "ok"]
    record["latency_measured_ok"] = describe(measured_ok)
    record["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _write(record, run_dir)
    if not args.keep_workspace:
        shutil.rmtree(ws_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
