"""Aggregate raw worker records into CSV/JSON summaries, an error log, and a Markdown report."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import psutil

from .measure import describe

LOGICAL_CPUS = psutil.cpu_count(logical=True) or 1
MIN_CPU_WINDOW_S = 2.0  # below this, aggregate CPU-time / wall-time is dominated by counter granularity

ORDER = ["bloom_classification", "academic_qa", "summarization", "bloom_transformation", "embedding_passages",
         "embedding_query", "faiss_search", "retrieval", "integrated_service", "api_bloom_classification",
         "api_academic_qa", "api_summarization", "api_bloom_transformation"]


def _load(run_dir: Path) -> list[dict[str, Any]]:
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_dir / "raw").glob("*.json"))]
    return sorted(recs, key=lambda r: ORDER.index(r["task"]) if r["task"] in ORDER else 99)


def _sum(vals: list[Any]) -> float | None:
    vals = [v for v in vals if v is not None]
    return float(sum(vals)) if vals else None


def _mean(vals: list[Any]) -> float | None:
    vals = [v for v in vals if v is not None]
    return float(sum(vals) / len(vals)) if vals else None


def _max(vals: list[Any]) -> float | None:
    vals = [v for v in vals if v is not None]
    return float(max(vals)) if vals else None


def summarize_record(rec: dict[str, Any]) -> dict[str, Any]:
    na: dict[str, str] = {}
    s: dict[str, Any] = {"operation": rec["task"], "mode": rec.get("mode"), "device_mode": rec.get("device_mode"),
                         "models": "; ".join(rec.get("models") or [])}
    if rec.get("skipped"):
        s["status"] = "skipped"
        s["na"] = {"all": rec.get("skip_reason", "skipped")}
        return s
    reqs = rec.get("requests", [])
    measured = [r for r in reqs if r["phase"] == "measured"]
    ok = [r for r in measured if r["status"] == "ok"]
    s["status"] = "completed" if reqs and not any(e["where"].startswith("load") or e["where"] == "import"
                                                  for e in rec.get("errors", [])) else "failed"
    ver = rec.get("cpu_verification") or {}
    s["cpu_verification"] = ver.get("status", "not_verified")
    s["cpu_verification_failed_checks"] = "; ".join(ver.get("failed_checks") or [])
    if not ver:
        na["cpu_verification"] = "no verification record (task failed before verification)"

    s["requests_measured"] = len(measured)
    for st in ("ok", "rejected", "error", "partial"):
        s[f"requests_{st}"] = sum(1 for r in measured if r["status"] == st)
    s["repeated_inputs"] = (rec.get("inputs") or {}).get("repeated_inputs")

    s["import_s"] = (rec.get("import") or {}).get("latency_s")
    stages = rec.get("load_stages", [])
    s["load_total_s"] = _sum([st.get("latency_s") for st in stages]) if stages else None
    s["load_stages"] = "; ".join(f"{st['stage']}={st['latency_s']:.3f}s" for st in stages if st.get("latency_s") is not None)
    if not stages:
        na["load_total_s"] = "no load stage (nothing to load or loading failed)"

    warm = [r for r in reqs if r["phase"] == "warmup"]
    first = warm[0] if warm else (measured[0] if measured else None)
    if first is not None and first["status"] in ("ok", "partial"):
        s["cold_latency_s"] = first["latency_s"]
        s["cold_definition"] = "first request after model load" + ("" if warm else " (no warm-up; also in measured set)")
    else:
        s["cold_latency_s"] = None
        na["cold_latency_s"] = "first request failed or no requests ran"

    lat = describe([r["latency_s"] for r in ok])
    for k in ("n", "mean", "median", "std", "p95", "min", "max"):
        s[f"warm_{k}_s" if k != "n" else "warm_n"] = lat.get(k)
    if lat.get("na_reason"):
        missing = ("std", "p95") if lat["n"] else ("mean", "median", "std", "p95", "min", "max")
        for k in missing:
            na[f"warm_{k}_s"] = lat["na_reason"]
        for k in ("peak_rss_mb", "peak_uss_mb", "process_cpu_util_pct_mean") if not lat["n"] else ():
            na.setdefault(k, lat["na_reason"])
    if lat.get("p95_note"):
        s["p95_note"] = lat["p95_note"]

    mem = rec.get("memory", {})
    if rec.get("mode") == "api":
        s["memory_scope"] = "server process" if (rec.get("api") or {}).get("server_pid") else "unavailable"
        s["peak_rss_mb"] = _max([r.get("server_peak_rss_mb_sampled") for r in reqs])
        s["peak_uss_mb"] = _max([r.get("server_peak_uss_mb_sampled") for r in reqs])
        s["lifetime_peak_rss_mb"] = mem.get("server_lifetime_peak_rss_mb")
        s["baseline_rss_mb"] = (mem.get("server_baseline") or {}).get("rss_mb")
        if s["peak_rss_mb"] is None:
            na["peak_rss_mb"] = (rec.get("api") or {}).get("server_metrics_na_reason", "server process not accessible")
    else:
        s["memory_scope"] = "benchmark process (one task per fresh process)"
        s["baseline_rss_mb"] = (mem.get("baseline") or {}).get("rss_mb")
        s["after_import_rss_mb"] = (mem.get("after_import") or {}).get("rss_mb")
        after_load = mem.get("after_load") or {}
        s["after_load_rss_mb"] = after_load.get("rss_mb")
        s["after_load_uss_mb"] = after_load.get("uss_mb")
        s["after_load_rss_minus_uss_mb"] = after_load.get("rss_minus_uss_mb")
        s["after_load_vms_mb"] = after_load.get("vms_mb")
        s["vms_semantics"] = after_load.get("vms_semantics")
        if after_load.get("uss_mb") is None:
            na["after_load_uss_mb"] = after_load.get("uss_na_reason", "no after-load snapshot (loading failed)")
        s["after_load_shared_mb"] = after_load.get("shared_mb")
        if after_load.get("shared_mb") is None:
            na["after_load_shared_mb"] = after_load.get("shared_na_reason", "not reported")
        if s["after_load_rss_mb"] is not None and s["after_import_rss_mb"] is not None:
            s["load_rss_increase_mb"] = round(s["after_load_rss_mb"] - s["after_import_rss_mb"], 2)
        if after_load.get("uss_mb") is not None and (mem.get("after_import") or {}).get("uss_mb") is not None:
            s["load_uss_increase_mb"] = round(after_load["uss_mb"] - mem["after_import"]["uss_mb"], 2)
        s["peak_rss_mb"] = _max([r.get("peak_rss_mb_sampled") for r in reqs] +
                                [st.get("peak_rss_mb_sampled") for st in stages])
        s["peak_uss_mb"] = _max([r.get("peak_uss_mb_sampled") for r in reqs] +
                                [st.get("peak_uss_mb_sampled") for st in stages])
        s["inference_peak_rss_mb"] = _max([r.get("peak_rss_mb_sampled") for r in reqs])
        s["inference_peak_uss_mb"] = _max([r.get("peak_uss_mb_sampled") for r in reqs])
        s["lifetime_peak_rss_mb"] = mem.get("lifetime_peak_rss_mb")
        s["lifetime_peak_rss_method"] = mem.get("lifetime_peak_rss_method")
        avail = [r.get("system_available_mb_min_edge") for r in reqs if r.get("system_available_mb_min_edge") is not None]
        s["min_system_available_mb"] = min(avail) if avail else None
        s["page_faults_per_request_mean"] = _mean([r.get("page_faults") for r in ok])
        if reqs and s["page_faults_per_request_mean"] is None:
            na["page_faults_per_request_mean"] = "page-fault counter not recorded (not exposed by psutil on this OS)"
        g = mem.get("gguf_mapped_resident_end") or mem.get("gguf_mapped_resident_after_load")
        if g is not None:
            s["gguf_mapped_resident_mb"] = g.get("value_mb")
            if g.get("value_mb") is None:
                na["gguf_mapped_resident_mb"] = g.get("na_reason", "not available")
    total_lat = _sum([r["latency_s"] for r in ok])
    cpu_key = "server_process_cpu_time_s" if rec.get("mode") == "api" else "process_cpu_time_s"
    cpu_time = _sum([r.get(cpu_key) for r in ok])
    if total_lat and total_lat >= MIN_CPU_WINDOW_S and cpu_time is not None:
        s["process_cpu_util_pct_mean"] = 100.0 * cpu_time / total_lat
        s["process_cpu_util_pct_of_machine_mean"] = s["process_cpu_util_pct_mean"] / LOGICAL_CPUS
    elif ok:
        s["process_cpu_util_pct_mean"] = s["process_cpu_util_pct_of_machine_mean"] = None
        reason = (f"measured requests total {total_lat or 0:.2f} s (< {MIN_CPU_WINDOW_S:.0f} s); OS CPU-time counters "
                  "advance in coarse ticks (~15.6 ms on Windows), too coarse for such short requests")
        na["process_cpu_util_pct_mean"] = na["process_cpu_util_pct_of_machine_mean"] = reason
    s["system_cpu_util_pct_mean"] = _mean([r.get("system_cpu_util_pct_mean") for r in ok])
    if s["system_cpu_util_pct_mean"] is None and ok:
        na["system_cpu_util_pct_mean"] = "no monitor sample fell inside the requests (requests shorter than the sampling interval)"

    s["sequential_requests_per_s"] = (len(ok) / total_lat) if total_lat else None

    # Generator throughput (runtime-reported token counts only).
    if any("generator_calls" in r for r in ok):
        s["generator_calls_mean"] = _mean([r.get("generator_calls") for r in ok])
        s["completion_tokens_mean"] = _mean([r.get("completion_tokens") for r in ok])
        s["prompt_tokens_mean"] = _mean([r.get("prompt_tokens") for r in ok])
        s["prompt_eval_tokens_mean"] = _mean([r.get("prompt_eval_tokens") for r in ok])
        toks, wall = _sum([r.get("completion_tokens") for r in ok]), _sum([r.get("generator_wall_s") for r in ok])
        s["completion_tokens_per_s"] = (toks / wall) if toks and wall else None
        s["completion_tokens_per_s_definition"] = "sum(completion tokens) / sum(llama call wall time), prefill included"
        s["decode_tokens_per_s_mean"] = _mean([r.get("decode_tokens_per_s") for r in ok])
        s["prompt_eval_tokens_per_s_mean"] = _mean([r.get("prompt_eval_tokens_per_s") for r in ok])
        for k in ("completion_tokens_mean", "prompt_tokens_mean", "completion_tokens_per_s"):
            if s[k] is None:
                na[k] = "no generator call in the measured requests returned llama.cpp usage counts"
        for k in ("decode_tokens_per_s_mean", "prompt_eval_tokens_per_s_mean", "prompt_eval_tokens_mean"):
            if s[k] is None:
                na[k] = "llama.cpp per-call performance counters unavailable or empty"
        s["length_capped_calls"] = _sum([r.get("length_capped_calls") for r in ok])
        gen = describe([r["latency_s"] for r in ok if r.get("generator_calls")])
        nogen = describe([r["latency_s"] for r in ok if not r.get("generator_calls")])
        s["generated_n"], s["generated_median_s"], s["generated_mean_s"] = gen["n"], gen["median"], gen["mean"]
        s["no_generation_n"], s["no_generation_median_s"] = nogen["n"], nogen["median"]
        if rec["task"] == "academic_qa":
            s["qa_not_in_notes"] = sum(1 for r in ok if r.get("not_in_notes"))
        if rec["task"] == "bloom_transformation":
            s["rewrite_attempts_mean"] = _mean([r.get("attempts") for r in ok])
            s["rewrite_reached_target"] = sum(1 for r in ok if r.get("reached_target"))
    if any("texts" in r for r in ok):
        s["texts_per_s"] = (_sum([r.get("texts") for r in ok]) or 0) / total_lat if total_lat else None
        s["embedding_dim"] = next((r.get("embedding_dim") for r in ok if r.get("embedding_dim")), None)
        s["input_tokens_mean"] = _mean([r.get("input_tokens") for r in ok])
    if rec["task"] == "bloom_classification":
        s["input_tokens_mean"] = _mean([r.get("input_tokens") for r in ok])
    fi = (rec.get("static") or {}).get("faiss_index")
    if fi:
        s.update({"faiss_ntotal": fi.get("ntotal"), "faiss_dim": fi.get("dim"), "faiss_search_k": fi.get("search_k"),
                  "faiss_serialized_bytes": fi.get("serialized_bytes")})
    rc = (rec.get("static") or {}).get("retrieval_corpus")
    if rc:
        s["retrieval_corpus_chunks"] = rc.get("faiss_ntotal")
    if rec["task"] == "integrated_service":
        for sub in ("classify", "qa", "summarize", "rewrite"):
            s[f"{sub}_s_mean"] = _mean([r.get(f"{sub}_s") for r in ok])
    s["errors"] = len(rec.get("errors", []))
    s["blocked_network_connections"] = len(rec.get("blocked_network_connections") or [])
    s["na"] = na
    return s


def api_overhead(summaries: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for name, s in summaries.items():
        if not name.startswith("api_"):
            continue
        direct = summaries.get(name[4:])
        row = {"operation": name[4:], "api_median_s": s.get("warm_median_s"),
               "direct_median_s": direct.get("warm_median_s") if direct else None}
        if row["api_median_s"] is not None and row["direct_median_s"] is not None:
            row["difference_of_medians_s"] = row["api_median_s"] - row["direct_median_s"]
            row["note"] = ("unpaired difference between a direct run and an API run on the same inputs; includes HTTP, "
                           "JSON, authentication and FastAPI dispatch, but also any server-state differences "
                           "(e.g. prompt cache contents)")
        else:
            row["difference_of_medians_s"] = None
            row["note"] = "N/A: needs both the direct and the API task to succeed in the same run"
        rows.append(row)
    return rows


def _fmt(v: Any, digits: int = 3) -> str:
    if v is None:
        return "N/A"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as handle:
        w = csv.DictWriter(handle, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("|".join(map(str, v)) if isinstance(v, list) else
                            json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()})


def build(run_dir: Path) -> Path:
    run_dir = Path(run_dir)
    recs = _load(run_dir)
    meta = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8")) if (run_dir / "run_metadata.json").is_file() else {}
    env = json.loads((run_dir / "environment.json").read_text(encoding="utf-8")) if (run_dir / "environment.json").is_file() else {}
    integrity = json.loads((run_dir / "integrity.json").read_text(encoding="utf-8")) if (run_dir / "integrity.json").is_file() else {}

    summaries = {r["task"]: summarize_record(r) for r in recs}
    (run_dir / "aggregate").mkdir(exist_ok=True)
    _write_csv(run_dir / "aggregate" / "summary.csv", [{k: v for k, v in s.items() if k != "na"} | {"na_reasons": s.get("na")}
                                                       for s in summaries.values()])
    overhead = api_overhead(summaries)
    (run_dir / "aggregate" / "summary.json").write_text(json.dumps({"operations": summaries, "api_overhead": overhead},
                                                                   indent=2, default=str), encoding="utf-8")
    req_rows = [{"task": r["task"], **row} for r in recs for row in r.get("requests", [])]
    if req_rows:
        _write_csv(run_dir / "raw" / "requests.csv", req_rows)
    with (run_dir / "errors.log").open("w", encoding="utf-8") as handle:
        n = 0
        for r in recs:
            for e in r.get("errors", []):
                n += 1
                handle.write(f"[{e['task']}] {e['where']} item={e.get('item_id')} {e['error_type']}: {e['message']}\n")
                if e.get("traceback"):
                    handle.write(e["traceback"].rstrip() + "\n")
                handle.write("\n")
        if not n:
            handle.write("No errors recorded.\n")

    for key, name in (("_artifacts_before", "artifact_verification.json"), ("_artifacts_after", "artifact_verification_after.json"),
                      ("_preflight", "preflight.json")):
        if (run_dir / name).is_file():
            meta[key] = json.loads((run_dir / name).read_text(encoding="utf-8"))
    md = _markdown(summaries, overhead, recs, meta, env, integrity)
    out = run_dir / "report.md"
    out.write_text(md, encoding="utf-8")
    return out


def _artifact_section(meta: dict[str, Any], recs: list[dict[str, Any]]) -> list[str]:
    before = meta.get("_artifacts_before")
    if not before:
        return ["## Deployed model artifacts", "", "- N/A: this run predates pinned-artifact verification.", ""]
    from .artifacts import load_lock, markdown_table

    after = meta.get("_artifacts_after") or {}
    L = ["## Deployed model artifacts", "",
         f"- Evaluation root: `{before.get('root')}`; expected identities from `{before.get('lock')}` "
         f"(SHA-256 `{before.get('lock_sha256')}`)",
         f"- Verified before the run: **{before.get('passed')}** ({before.get('method')}); "
         f"after the run: **{after.get('passed', 'N/A')}**", ""]
    L += markdown_table(before, load_lock())
    L += ["", "| Dataset | Path | SHA-256 (this copy) | Status |", "|---|---|---|---|"]
    for key, r in before.get("datasets", {}).items():
        L.append(f"| {key} | `{r['path']}` | `{r.get('sha256', 'N/A')}` | {r['status']} |")
    L += ["", "Loaded-path checks (direct operations: the production loaders must have used the pinned files; "
          "API operations: SHA-256 of the files the server process maps or is configured with):", "",
          "| Operation | Checks | Result |", "|---|---|---|"]
    for r in recs:
        checks = r.get("artifact_checks") or []
        if checks:
            ok = all(c.get("passed") is not False for c in checks)
            L.append(f"| {r['task']} | {', '.join(c['check'] for c in checks)} | {'all passed' if ok else 'FAILED'} |")
        else:
            L.append(f"| {r['task']} | none recorded | N/A: worker stopped before loading models |")
    if meta.get("aborted"):
        L += ["", f"**Run stopped:** {meta['aborted']}"]
    return L + [""]


def _configuration_section(meta: dict[str, Any], recs: list[dict[str, Any]]) -> list[str]:
    if not meta.get("profile"):
        return []
    L = ["## Configuration", "",
         f"- Profile: `{meta['profile']}` — {meta.get('profile_description', '')}"
         + (" — **EXPERIMENTAL, not the production configuration**" if meta.get("profile_experimental") else ""),
         "- Applied to worker processes only (environment variables; `.env` and production files are untouched): "
         + ", ".join(f"`{k}={v}`" for k, v in (meta.get("profile_env") or {}).items())]
    settings = next((r.get("runtime_environment", {}).get("settings") for r in recs
                     if r.get("runtime_environment", {}).get("settings")), None)
    if settings:
        keys = ("generator_model_path", "bloom_model_dir", "generator_context_tokens", "generator_threads",
                "generator_batch_threads", "generator_gpu_layers", "generator_prompt_cache_mb", "retrieval_encoder")
        L.append("- Effective settings in the workers: " + ", ".join(f"`{k}={settings.get(k)}`" for k in keys))
        L.append("- `generator_batch_threads` is not set by the packaged configuration; it defaults to the number of "
                 "physical cores of the machine that runs the benchmark.")
    if meta.get("shell_values_ignored"):
        L.append("- Shell values removed from the workers' environment: "
                 + ", ".join(f"`{k}`" for k in meta["shell_values_ignored"]))
    pre = meta.get("_preflight") or {}
    if pre:
        by = {r["check"]: r for r in pre.get("checks", [])}

        def val(name: str) -> str:
            r = by.get(name)
            return f"{r['status']} ({r['value']})" if r else "N/A"

        L += [f"- Preflight: **{'passed' if pre.get('passed') else 'failed'}**; warnings: {', '.join(pre.get('warnings') or []) or 'none'}"
              + ("; version mismatches allowed by `--allow-version-mismatch`" if pre.get("allow_version_mismatch") else ""),
              f"- Python {val('python_version')}; packages vs packaged reference: {val('packages_match_packaged_reference')}",
              f"- PyTorch: {val('torch_cpu_only_build')}; llama.cpp: {val('llama_cpp_build_cpu_only')}; "
              f"llama.cpp libraries identical to the package: {val('llama_cpp_libraries_match_package')}"]
    return L + [""]


def _markdown(summaries: dict[str, dict[str, Any]], overhead: list[dict[str, Any]], recs: list[dict[str, Any]],
              meta: dict[str, Any], env: dict[str, Any], integrity: dict[str, Any]) -> str:
    notes: list[str] = []

    def cell(s: dict[str, Any], key: str, digits: int = 3) -> str:
        v = s.get(key)
        if v is not None:
            return _fmt(v, digits)
        reason = (s.get("na") or {}).get(key) or (s.get("na") or {}).get("all")
        if not reason:
            return "—"
        notes.append(f"{s['operation']} / {key}: {reason}")
        return f"N/A[{len(notes)}]"

    hw = env.get("hardware", {})
    L = [f"# EduGuard CPU benchmark report", "",
         f"- Run: `{meta.get('run_id', '?')}` (started {meta.get('started_utc', '?')}, finished {meta.get('finished_utc', '?')})",
         f"- Configuration profile: `{meta.get('profile', 'N/A (run predates profiles)')}`; device mode: `{meta.get('device', '?')}`; protocol: {meta.get('warmup', '?')} warm-up + {meta.get('runs', '?')} measured "
         f"requests per operation, sequential, one fresh process per operation"
         + (" — **smoke test, not a full benchmark**" if meta.get("smoke") else ""),
         f"- Hardware: {hw.get('cpu_model', '?')}, {hw.get('physical_cores', '?')} physical / {hw.get('logical_cores', '?')} logical cores, "
         f"{_fmt(hw.get('total_ram_mb'), 0)} MB RAM; OS: {env.get('os', {}).get('platform', '?')}",
         f"- Command: `{meta.get('command', '?')}`"]
    overrides = meta.get("settings_overrides_from_environment") or {}
    if overrides:  # runs recorded before configuration profiles existed
        L.append("- **Settings overridden from the shell environment** (results describe these artifacts, not the "
                 "configured defaults): " + ", ".join(f"`{k}={v}`" for k, v in overrides.items()))
    L.append("")
    L += _artifact_section(meta, recs)
    L += _configuration_section(meta, recs)

    L += ["## CPU execution verification", "",
          "| Operation | Status | Failed checks |", "|---|---|---|"]
    for s in summaries.values():
        L.append(f"| {s['operation']} | {s.get('cpu_verification', s.get('status'))} | {s.get('cpu_verification_failed_checks') or '—'} |")
    L += ["", "`verified_cpu` means every required check passed: no CUDA in the process, model parameters on `cpu`, "
          "llama.cpp `n_gpu_layers` = 0 (or a CPU-only build), and no GPU runtime library mapped into the process. "
          "Any other status means CPU-only execution is **not** claimed for that operation.", ""]

    L += ["## Summary per operation", "",
          "| Operation | Status | Load (s) | Cold (s) | Warm mean (s) | Median (s) | Std (s) | p95 (s) | Min (s) | Max (s) | Peak RSS (MB) | Peak USS (MB) | Throughput | OK / measured |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in summaries.values():
        if s.get("status") == "skipped":
            reason = s["na"]["all"]
            notes.append(f"{s['operation']}: {reason}")
            L.append(f"| {s['operation']} | skipped | " + " | ".join([f"N/A[{len(notes)}]"] * 11) + " | 0 / 0 |")
            continue
        if s.get("completion_tokens_per_s") is not None:
            dec = s.get("decode_tokens_per_s_mean")
            thr = (f"{dec:.1f} decode tok/s; " if dec is not None else "") + f"{s['completion_tokens_per_s']:.2f} end-to-end tok/s"
        elif s.get("texts_per_s") is not None:
            thr = f"{s['texts_per_s']:.2f} texts/s"
        elif s.get("sequential_requests_per_s") is not None:
            thr = f"{s['sequential_requests_per_s']:.2f} req/s"
        else:
            thr = "N/A"
        L.append("| " + " | ".join([
            s["operation"], s.get("status", "?"), cell(s, "load_total_s"), cell(s, "cold_latency_s"),
            cell(s, "warm_mean_s"), cell(s, "warm_median_s"), cell(s, "warm_std_s"), cell(s, "warm_p95_s"),
            cell(s, "warm_min_s"), cell(s, "warm_max_s"), cell(s, "peak_rss_mb", 1), cell(s, "peak_uss_mb", 1), thr,
            f"{s.get('requests_ok', 0)} / {s.get('requests_measured', 0)}"]) + " |")
    L += ["", "Warm statistics use successful measured requests only. Peak RSS/USS are the maximum sampled values "
          "during loading and requests in that operation's process. API rows report the server process.", ""]

    L += ["## Memory detail (direct operations)", "",
          "| Operation | Baseline RSS | After import RSS | After load RSS | After load USS | RSS − USS after load | GGUF mapped resident | Inference peak RSS | Inference peak USS | Lifetime peak RSS | VMS after load | Min. system RAM available | Page faults / request |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in summaries.values():
        if s.get("mode") != "direct" or s.get("status") == "skipped":
            continue
        L.append("| " + " | ".join([s["operation"]] + [cell(s, k, 1) for k in (
            "baseline_rss_mb", "after_import_rss_mb", "after_load_rss_mb", "after_load_uss_mb",
            "after_load_rss_minus_uss_mb", "gguf_mapped_resident_mb", "inference_peak_rss_mb", "inference_peak_uss_mb",
            "lifetime_peak_rss_mb", "after_load_vms_mb", "min_system_available_mb")]
            + [cell(s, "page_faults_per_request_mean", 0)]) + " |")
    vms_sem = next((s.get("vms_semantics") for s in summaries.values() if s.get("vms_semantics")), None)
    L += ["", "All values in MB, measured with psutil. RSS (Windows: working set) includes resident pages of the "
          "memory-mapped GGUF file, which are file-backed and shareable; USS counts only pages private to the process. "
          "`GGUF mapped resident` is the resident portion of the GGUF mapping, not the file size. Model file sizes are "
          "never added to memory figures. "
          + ("VMS on Windows is psutil's private commit (pagefile usage), not virtual address-space size. "
             if vms_sem == "private_commit_pagefile" else "")
          + "USS during inference is sampled less often than RSS (see `uss_sample_interval_s`). "
          "After-load values can understate the working footprint when weights are memory-mapped and paged in on "
          "first use; the inference peak columns are the operative footprint. `Min. system RAM available` is the lowest "
          "machine-wide available memory seen at request boundaries; `Page faults / request` (Windows: soft + hard "
          "faults) rising together with falling CPU utilization indicates memory pressure, which slows inference on "
          "machines with little free RAM.", ""]

    L += ["## CPU utilization and throughput", "",
          "| Operation | Process CPU % (100 = 1 core) | Process CPU % of machine | System CPU % | Gen. calls / req | Prompt tok / req | Prompt tok evaluated / req | Completion tok / req | Completion tok/s | Decode tok/s | Prefill tok/s | Input tok / req | Embedding dim |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in summaries.values():
        if s.get("status") == "skipped":
            continue
        L.append("| " + " | ".join([s["operation"]] + [cell(s, k, 1) for k in (
            "process_cpu_util_pct_mean", "process_cpu_util_pct_of_machine_mean", "system_cpu_util_pct_mean",
            "generator_calls_mean", "prompt_tokens_mean", "prompt_eval_tokens_mean", "completion_tokens_mean",
            "completion_tokens_per_s", "decode_tokens_per_s_mean", "prompt_eval_tokens_per_s_mean",
            "input_tokens_mean", "embedding_dim")]) + " |")
    L += ["", "Token counts come from llama.cpp's own `usage` and timing counters for each generator call; nothing is "
          "estimated. `Prompt tok evaluated` is lower than `Prompt tok` when the production prompt cache or KV-prefix "
          "reuse restored part of the prompt.", "",
          "Legend for all tables: `—` = metric does not apply to this operation (e.g. tokens for FAISS search); "
          "`N/A[k]` = applicable but not measured, with the reason listed under *N/A reasons*.", ""]

    extra = [s for s in summaries.values() if s.get("faiss_ntotal") or s.get("qa_not_in_notes") is not None
             or s.get("rewrite_attempts_mean") is not None or s.get("classify_s_mean") is not None]
    if extra:
        L += ["## Operation-specific observations", ""]
        for s in extra:
            if s.get("faiss_ntotal"):
                L.append(f"- {s['operation']}: FAISS IndexFlatL2 with {s['faiss_ntotal']} vectors × {s['faiss_dim']} dims, "
                         f"search k={s['faiss_search_k']}, serialized index {s['faiss_serialized_bytes']:,} bytes.")
            if s.get("qa_not_in_notes") is not None:
                L.append(f"- {s['operation']}: {s['qa_not_in_notes']} of {s.get('requests_ok')} measured answers were the "
                         "production \"notes don't cover this\" response. Median latency with generation "
                         f"{_fmt(s.get('generated_median_s'))} s (n={s.get('generated_n')}), without generation "
                         f"{_fmt(s.get('no_generation_median_s'))} s (n={s.get('no_generation_n')}).")
            if s.get("rewrite_attempts_mean") is not None:
                L.append(f"- {s['operation']}: mean {s['rewrite_attempts_mean']:.2f} generation attempts per rewrite "
                         f"(production verify-and-retry); classifier-verified target level reached in "
                         f"{s.get('rewrite_reached_target')} of {s.get('requests_ok')} requests.")
            if s.get("classify_s_mean") is not None:
                L.append(f"- {s['operation']}: mean sub-step latency classify {_fmt(s.get('classify_s_mean'))} s, "
                         f"QA {_fmt(s.get('qa_s_mean'))} s, summarize {_fmt(s.get('summarize_s_mean'))} s, "
                         f"rewrite {_fmt(s.get('rewrite_s_mean'))} s (all models co-resident).")
        L.append("")

    if overhead:
        L += ["## Application (API) overhead", "", "| Operation | API median (s) | Direct median (s) | Difference (s) | Note |",
              "|---|---|---|---|---|"]
        for o in overhead:
            L.append(f"| {o['operation']} | {_fmt(o['api_median_s'])} | {_fmt(o['direct_median_s'])} | "
                     f"{_fmt(o['difference_of_medians_s'])} | {o['note']} |")
        L.append("")

    L += ["## Failures", ""]
    any_fail = False
    for s in summaries.values():
        bad = (s.get("requests_rejected", 0) or 0) + (s.get("requests_error", 0) or 0) + (s.get("requests_partial", 0) or 0)
        if bad or s.get("status") == "failed" or s.get("errors"):
            any_fail = True
            L.append(f"- {s['operation']}: rejected {s.get('requests_rejected', 0)}, errors {s.get('requests_error', 0)}, "
                     f"partial {s.get('requests_partial', 0)}, error-log entries {s.get('errors', 0)}"
                     + (" — operation failed before completing" if s.get("status") == "failed" else ""))
    if not any_fail:
        L.append("- None recorded.")
    blocked = sum(s.get("blocked_network_connections", 0) or 0 for s in summaries.values())
    L += [f"- Outbound network connections blocked by the offline guard: {blocked}", ""]

    L += ["## Integrity", ""]
    if integrity:
        L.append(f"- Model weights, adapters and configuration unchanged: **{integrity.get('unchanged')}** "
                 f"({integrity.get('method')}); changed: {', '.join(integrity.get('changed_files') or []) or 'none'}")
        if integrity.get("missing_files"):
            L.append(f"- Files present before the run but missing afterwards: {', '.join(integrity['missing_files'])}")
    else:
        L.append("- N/A: integrity check not recorded")
    L += ["", "## Method notes", "",
          "- Every operation calls the production service functions (`backend.service.service`) with production loaders "
          "and settings; API operations call the existing FastAPI routes with normal authentication.",
          "- CPU mode sets `CUDA_VISIBLE_DEVICES=''` and `GENERATOR_GPU_LAYERS=0` in the benchmark process environment only; "
          "`.env` and installed packages are untouched.",
          "- Warm-up and measured requests use different fixed inputs, so the generator's KV-prefix reuse and prompt cache "
          "(production behaviour, left enabled) never see a repeated prompt. Inputs are identified in "
          "`input_manifest.json` by ID and SHA-256 only.",
          "- Requests run one at a time; throughput is sequential single-client throughput, not concurrent capacity.",
          "- p95 from 10 requests is interpolated near the maximum and is indicative only.", ""]
    if notes:
        L += ["## N/A reasons", ""] + [f"{i}. {n}" for i, n in enumerate(notes, 1)] + [""]
    return "\n".join(L)
