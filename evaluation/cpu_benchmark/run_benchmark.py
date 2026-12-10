"""EduGuard CPU benchmark orchestrator.

Runs each selected operation sequentially in its own fresh worker process, then aggregates the
results into a timestamped directory under evaluation/cpu_benchmark/results/.

Every run first verifies the pinned deployed artifacts (artifacts.lock.json: paths, sizes, SHA-256)
and the environment (preflight.py) and stops if any check fails; it never falls back to another model.

Examples (from the evaluation root, i.e. the transfer bundle, with its virtual environment):
    python -m evaluation.cpu_benchmark.run_benchmark --smoke
    python -m evaluation.cpu_benchmark.run_benchmark --profile production --warmup 3 --runs 10
    python -m evaluation.cpu_benchmark.run_benchmark --profile ctx2048 --warmup 3 --runs 10
    python -m evaluation.cpu_benchmark.run_benchmark --api --api-url http://127.0.0.1:8000
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.cpu_benchmark import artifacts, hardware, inputs, profiles, report  # noqa: E402
from evaluation.cpu_benchmark.worker import ARTIFACT_EXIT  # noqa: E402

DIRECT_TASKS = ["bloom_classification", "embedding_passages", "embedding_query", "faiss_search", "retrieval",
                "academic_qa", "summarization", "bloom_transformation", "integrated_service"]
API_TASKS = ["api_bloom_classification", "api_summarization", "api_bloom_transformation", "api_academic_qa"]
SMOKE_TASKS = ["embedding_query", "faiss_search", "bloom_classification", "academic_qa"]
DEFAULT_OUTPUT = REPO_ROOT / "evaluation" / "cpu_benchmark" / "results"
_child_env = profiles.child_env


def _parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Reproducible CPU benchmark of EduGuard's production inference paths.")
    ap.add_argument("--profile", choices=sorted(profiles.PROFILES), default="production",
                    help="production: packaged configuration (default). ctx2048: experimental 2048-token context.")
    ap.add_argument("--device", choices=("cpu", "production"), default="cpu",
                    help="cpu: force and verify CPU-only execution (default). production: leave GPU settings "
                         "unchanged and only report which device was used.")
    ap.add_argument("--allow-version-mismatch", action="store_true",
                    help="run even if Python/package/llama.cpp build differ from the packaged reference (recorded)")
    ap.add_argument("--tasks", default="all", help=f"comma-separated subset of: {', '.join(DIRECT_TASKS)} (default: all)")
    ap.add_argument("--warmup", type=int, default=3, help="warm-up requests per operation (default 3)")
    ap.add_argument("--runs", type=int, default=10, help="measured requests per operation (default 10)")
    ap.add_argument("--smoke", action="store_true",
                    help=f"quick check: tasks {', '.join(SMOKE_TASKS)} with 1 warm-up and 2 measured requests "
                         "unless --tasks/--warmup/--runs are given explicitly")
    ap.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    ap.add_argument("--task-timeout", type=float, default=4 * 3600, help="seconds per operation before it is stopped")
    ap.add_argument("--sample-interval", type=float, default=0.1, help="RSS / CPU sampling interval in seconds")
    ap.add_argument("--uss-interval", type=float, default=1.0, help="USS sampling interval in seconds (USS reads are slower)")
    ap.add_argument("--keep-workspace", action="store_true", help="keep the temporary benchmark FAISS stores")
    ap.add_argument("--api", action="store_true", help="also benchmark a running local API server")
    ap.add_argument("--api-only", action="store_true", help="run only the API tasks")
    ap.add_argument("--api-url", default="http://127.0.0.1:8000")
    ap.add_argument("--api-tasks", default=",".join(API_TASKS))
    ap.add_argument("--api-allow-workspace-writes", action="store_true",
                    help="allow api_academic_qa to index (and afterwards clear) benchmark notes in an EMPTY student workspace")
    ap.add_argument("--api-timeout", type=float, default=1800.0)
    ap.add_argument("--report-only", metavar="RUN_DIR", help="rebuild report files for an existing run directory")
    args = ap.parse_args()
    explicit = {a.split("=")[0] for a in sys.argv[1:] if a.startswith("--")}
    if args.smoke:
        if "--tasks" not in explicit:
            args.tasks = ",".join(SMOKE_TASKS)
        if "--warmup" not in explicit:
            args.warmup = 1
        if "--runs" not in explicit:
            args.runs = 2
    if args.warmup < 0 or args.runs < 1:
        ap.error("--warmup must be >= 0 and --runs >= 1")
    return args


def _task_list(args: argparse.Namespace) -> list[str]:
    tasks: list[str] = []
    if not args.api_only:
        tasks = DIRECT_TASKS if args.tasks == "all" else [t.strip() for t in args.tasks.split(",") if t.strip()]
        unknown = [t for t in tasks if t not in DIRECT_TASKS]
        if unknown:
            raise SystemExit(f"unknown task(s): {', '.join(unknown)}")
    if args.api or args.api_only:
        api = [t.strip() for t in args.api_tasks.split(",") if t.strip()]
        unknown = [t for t in api if t not in API_TASKS]
        if unknown:
            raise SystemExit(f"unknown API task(s): {', '.join(unknown)}")
        tasks += api
    return tasks


def _run_worker(task: str, args: argparse.Namespace, run_dir: Path) -> dict[str, Any]:
    cmd = [sys.executable, "-m", "evaluation.cpu_benchmark.worker", "--task", task, "--run-dir", str(run_dir),
           "--device", args.device, "--warmup", str(args.warmup), "--runs", str(args.runs),
           "--profile", args.profile, "--artifact-snapshot", str(run_dir / "artifact_snapshot.json"),
           "--sample-interval", str(args.sample_interval), "--uss-interval", str(args.uss_interval),
           "--api-url", args.api_url, "--api-timeout", str(args.api_timeout)]
    if args.keep_workspace:
        cmd.append("--keep-workspace")
    if args.api_allow_workspace_writes:
        cmd.append("--api-allow-workspace-writes")
    log_path = run_dir / "logs" / f"{task}.log"
    import psutil

    info: dict[str, Any] = {"task": task, "available_ram_mb_before": round(psutil.virtual_memory().available / 2**20, 1)}
    t0 = time.perf_counter()
    timed_out = threading.Event()
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace", env=_child_env())

        def _kill() -> None:
            timed_out.set()
            proc.kill()

        watchdog = threading.Timer(args.task_timeout, _kill)
        watchdog.start()
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                log.write(line)
                if line.startswith(f"[{task}]"):
                    print("  " + line.rstrip(), flush=True)
            proc.wait()
        finally:
            watchdog.cancel()
    if timed_out.is_set():
        info["timeout"] = True
    info["exit_code"] = proc.returncode
    info["wall_s"] = round(time.perf_counter() - t0, 2)
    raw = run_dir / "raw" / f"{task}.json"
    if not raw.is_file():
        reason = (f"worker stopped after the {args.task_timeout:.0f}s timeout" if info.get("timeout")
                  else f"worker exited with code {proc.returncode} before writing results")
        raw.write_text(json.dumps({"task": task, "mode": "api" if task.startswith("api_") else "direct",
                                   "device_mode": args.device, "requests": [], "load_stages": [], "memory": {},
                                   "errors": [{"task": task, "where": "worker", "item_id": None,
                                               "error_type": "WorkerFailure", "message": f"{reason}; see logs/{task}.log",
                                               "traceback": ""}]}, indent=2), encoding="utf-8")
    elif info.get("timeout"):
        rec = json.loads(raw.read_text(encoding="utf-8"))
        rec.setdefault("errors", []).append({"task": task, "where": "worker", "item_id": None, "error_type": "Timeout",
                                             "message": f"stopped after {args.task_timeout:.0f}s", "traceback": ""})
        raw.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return info


RUN_README = """# EduGuard CPU benchmark run `{run_id}`

Generated by `evaluation/cpu_benchmark/run_benchmark.py`. Command:

    {command}

| File | Contents |
|---|---|
| `report.md` | Human-readable report: deployed artifacts, configuration, CPU verification, per-operation summary, memory, CPU/throughput, failures, integrity |
| `preflight.json` | Environment checks before the run (versions, CPU-only builds, artifacts, offline loading, RAM/disk) |
| `artifact_verification.json`, `artifact_verification_after.json` | Path, size and SHA-256 of every pinned model, config and dataset file before and after the run |
| `aggregate/summary.csv`, `aggregate/summary.json` | One row per operation (latency statistics, memory, CPU, throughput, N/A reasons) |
| `raw/<operation>.json` | Complete record per operation: load stages, every request, memory snapshots, CPU verification checks, settings |
| `raw/requests.csv` | Every warm-up and measured request across operations |
| `environment.json` | Hardware, OS, Python, git commit, model artifact sizes/hashes (disk sizes, not memory) |
| `input_manifest.json` | Datasets (path, SHA-256) and the exact item IDs used; input text is never stored |
| `integrity.json` | Model/config file hashes before and after the run |
| `run_metadata.json` | Protocol, task list, per-worker exit codes and wall time |
| `errors.log` | Every recorded failure with traceback |
| `logs/<operation>.log` | Worker console output |

Protocol: {warmup} warm-up + {runs} measured requests per operation, sequential, one fresh process per
operation, configuration profile `{profile}`, device mode `{device}`. Missing values are `null` in JSON/CSV and `N/A` (with reason) in the report.
"""


def main() -> int:
    args = _parse()
    if args.report_only:
        print(report.build(Path(args.report_only)))
        return 0
    tasks = _task_list(args)
    run_id = (time.strftime("%Y%m%d_%H%M%S") + f"_{args.profile}_{args.device}" + ("_smoke" if args.smoke else ""))
    run_dir = Path(args.output_dir).resolve() / run_id
    (run_dir / "raw").mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(exist_ok=True)
    command = " ".join(shlex.quote(a) for a in [Path(sys.executable).name, "-m", "evaluation.cpu_benchmark.run_benchmark", *sys.argv[1:]])
    profile = profiles.PROFILES[args.profile]
    meta: dict[str, Any] = {"run_id": run_id, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            "command": command, "profile": args.profile, "profile_description": profile["description"],
                            "profile_experimental": profile["experimental"], "profile_env": profile["env"],
                            "pinned_artifact_env": artifacts.pinned_env(), "evaluation_root": str(REPO_ROOT),
                            "device": args.device, "warmup": args.warmup, "runs": args.runs, "smoke": args.smoke,
                            "tasks": tasks, "workers": [],
                            "shell_values_ignored": profiles.ignored_shell_settings()}
    print(f"EduGuard CPU benchmark ({args.profile}) -> {run_dir}")

    print("Preflight: verifying deployed artifacts (SHA-256), configuration and environment...", flush=True)
    # Separate process: torch and llama.cpp must not stay loaded in the orchestrator during measurements.
    pre_cmd = [sys.executable, "-m", "evaluation.cpu_benchmark.preflight", "--profile", args.profile,
               "--skip-llama-test", "--json", str(run_dir / "preflight.json")]
    if args.allow_version_mismatch:
        pre_cmd.append("--allow-version-mismatch")
    with (run_dir / "logs" / "preflight.log").open("w", encoding="utf-8") as log:
        subprocess.run(pre_cmd, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=1800, env=_child_env())
    if not (run_dir / "preflight.json").is_file():
        print(f"STOPPED: preflight did not complete; see {run_dir / 'logs' / 'preflight.log'}")
        return 2
    pre = json.loads((run_dir / "preflight.json").read_text(encoding="utf-8"))
    (run_dir / "artifact_verification.json").write_text(json.dumps(pre["artifact_verification"], indent=2), encoding="utf-8")
    meta["preflight"] = {"passed": pre["passed"], "failed": pre["failed"], "warnings": pre["warnings"]}
    (run_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if not pre["passed"]:
        for r in pre["checks"]:
            if r["status"] == "FAIL":
                print(f"  FAIL {r['group']}/{r['check']}: {r['value']}", flush=True)
        print(f"STOPPED: preflight failed ({', '.join(pre['failed'])}). Nothing was benchmarked; see {run_dir / 'preflight.json'}.")
        return 2
    for w in pre["warnings"]:
        print(f"  WARN {w}", flush=True)
    (run_dir / "artifact_snapshot.json").write_text(json.dumps(artifacts.file_snapshot(pre["artifact_verification"])),
                                                    encoding="utf-8")

    env = hardware.static_environment()
    before = hardware.artifact_hashes(with_sha=True)
    env["model_artifacts"] = {"note": "disk sizes and hashes of model/config files; not memory usage", "files": before}
    (run_dir / "environment.json").write_text(json.dumps(env, indent=2, default=str), encoding="utf-8")
    (run_dir / "input_manifest.json").write_text(json.dumps(
        {"policy": "item IDs, lengths and SHA-256 hashes only; no input or output text is stored",
         "tasks": {t: inputs.manifest_for(t, args.warmup, args.runs) for t in tasks}}, indent=2), encoding="utf-8")

    for task in tasks:
        print(f"[{tasks.index(task) + 1}/{len(tasks)}] {task}", flush=True)
        info = _run_worker(task, args, run_dir)
        meta["workers"].append(info)
        (run_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if info.get("exit_code") == ARTIFACT_EXIT:
            meta["aborted"] = (f"{task}: the loaded model or effective configuration was not the pinned deployed one; "
                               f"remaining operations were not run (see raw/{task}.json)")
            print(f"STOPPED: {meta['aborted']}", flush=True)
            break

    after = hardware.artifact_hashes(with_sha=True)
    integrity = hardware.compare_integrity(before, after)
    integrity.update({"before": before, "after": after})
    (run_dir / "integrity.json").write_text(json.dumps(integrity, indent=2), encoding="utf-8")
    post = artifacts.verify()
    (run_dir / "artifact_verification_after.json").write_text(json.dumps(post, indent=2), encoding="utf-8")
    meta["artifacts_verified_after_run"] = post["passed"]
    if not args.keep_workspace:
        shutil.rmtree(run_dir / "_workspace", ignore_errors=True)
    meta["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (run_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (run_dir / "README.md").write_text(RUN_README.format(run_id=run_id, command=command, warmup=args.warmup,
                                                         runs=args.runs, device=args.device, profile=args.profile),
                                       encoding="utf-8")
    out = report.build(run_dir)
    print(f"Report: {out}")
    print(f"Integrity (model/config files unchanged): {integrity['unchanged']}; "
          f"pinned artifacts verified after run: {post['passed']}")
    return 3 if meta.get("aborted") else 0


if __name__ == "__main__":
    sys.exit(main())
