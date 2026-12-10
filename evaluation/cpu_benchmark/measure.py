"""Process resource measurement: memory snapshots, per-request sampling, latency statistics."""
from __future__ import annotations

import math
import os
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator

import psutil

MB = 1024.0 * 1024.0
NA = None  # serialized as null; the report renders it as N/A with the recorded reason


def _mb(value: Any) -> float | None:
    return round(float(value) / MB, 2) if isinstance(value, (int, float)) else None


def memory_snapshot(proc: psutil.Process | None = None, *, with_uss: bool = True) -> dict[str, Any]:
    """One reading of the process's memory counters, with platform-specific meaning recorded.

    rss_mb: resident set (Windows: working set). Includes resident pages of memory-mapped files
            such as the GGUF weights, which are file-backed and shareable.
    uss_mb: unique set size, pages private to this process (excludes shared/file-backed pages).
    vms_mb: Linux/macOS virtual address-space size; on Windows psutil reports private commit
            (pagefile usage) under this name, which is not virtual address-space size.
    """
    proc = proc or psutil.Process()
    out: dict[str, Any] = {"t": time.time()}
    try:
        info = proc.memory_info()
    except psutil.Error as exc:
        return {"t": time.time(), "error": f"memory_info failed: {exc}"}
    out["rss_mb"] = _mb(info.rss)
    out["vms_mb"] = _mb(info.vms)
    out["vms_semantics"] = "private_commit_pagefile" if sys.platform == "win32" else "virtual_address_space"
    if sys.platform == "win32":
        out["private_bytes_mb"] = _mb(getattr(info, "private", None))
        out["peak_working_set_mb"] = _mb(getattr(info, "peak_wset", None))
        out["shared_mb"] = None
        out["shared_na_reason"] = "psutil does not expose shared working-set size on Windows"
    else:
        out["shared_mb"] = _mb(getattr(info, "shared", None))
    if with_uss:
        try:
            full = proc.memory_full_info()
            out["uss_mb"] = _mb(getattr(full, "uss", None))
            if getattr(full, "pss", None) is not None:
                out["pss_mb"] = _mb(full.pss)
            if getattr(full, "swap", None) is not None:
                out["swap_mb"] = _mb(full.swap)
        except (psutil.AccessDenied, psutil.Error) as exc:
            out["uss_mb"] = None
            out["uss_na_reason"] = f"memory_full_info unavailable: {exc}"
    if out.get("rss_mb") is not None and out.get("uss_mb") is not None:
        # Measured difference, not an estimate: resident pages that are not private to the process
        # (shared libraries and memory-mapped model files).
        out["rss_minus_uss_mb"] = round(out["rss_mb"] - out["uss_mb"], 2)
    try:
        out["num_threads"] = proc.num_threads()
    except psutil.Error:
        pass
    return out


def lifetime_peak_rss_mb(proc: psutil.Process | None = None) -> tuple[float | None, str]:
    """Process-lifetime peak resident memory reported by the OS."""
    proc = proc or psutil.Process()
    if sys.platform == "win32":
        try:
            return _mb(proc.memory_info().peak_wset), "Windows peak working set (PROCESS_MEMORY_COUNTERS.PeakWorkingSetSize)"
        except psutil.Error as exc:
            return None, f"peak_wset unavailable: {exc}"
    if proc.pid != os.getpid():
        return None, "lifetime peak RSS is only available for the measuring process on this platform"
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        scale = 1.0 if sys.platform == "darwin" else 1024.0  # macOS bytes, Linux kilobytes
        return _mb(peak * scale), "getrusage ru_maxrss"
    except Exception as exc:  # pragma: no cover
        return None, f"getrusage unavailable: {exc}"


def mapped_file_resident_mb(suffixes: tuple[str, ...], proc: psutil.Process | None = None) -> dict[str, Any]:
    """Resident size of memory mappings whose path ends with one of ``suffixes`` (e.g. '.gguf')."""
    proc = proc or psutil.Process()
    try:
        maps = proc.memory_maps(grouped=True)
    except (psutil.AccessDenied, psutil.Error, NotImplementedError) as exc:
        return {"value_mb": None, "na_reason": f"memory_maps unavailable: {exc}"}
    total, paths = 0, []
    for m in maps:
        path = str(getattr(m, "path", "") or "")
        if path.lower().endswith(suffixes):
            total += int(getattr(m, "rss", 0) or 0)
            paths.append(os.path.basename(path))
    if not paths:
        return {"value_mb": None, "na_reason": f"no mapping with suffix {suffixes} found", "files": []}
    return {"value_mb": _mb(total), "files": sorted(set(paths))}


class ProcessMonitor:
    """Runs monitor.py against ``pid`` and collects its samples (t, rss_mb, uss_mb|None, sys_cpu, uss_read_s|None)."""

    def __init__(self, pid: int, interval: float = 0.1, uss_interval: float = 1.0) -> None:
        repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.interval = max(0.02, float(interval))
        self.samples: list[tuple[float, float, float | None, float, float | None]] = []
        self._lock = threading.Lock()
        self._proc = subprocess.Popen(
            [sys.executable, "-m", "evaluation.cpu_benchmark.monitor", "--pid", str(pid),
             "--interval", str(self.interval), "--uss-interval", str(uss_interval)],
            cwd=repo_root, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True)
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        deadline = time.time() + 30
        while not self.samples and time.time() < deadline and self._proc.poll() is None:
            time.sleep(0.05)
        self.pid = self._proc.pid

    def _read(self) -> None:
        assert self._proc.stdout is not None
        for line in self._proc.stdout:
            parts = line.split()
            if len(parts) != 5:
                continue
            try:
                rec = (float(parts[0]), int(parts[1]) / MB, int(parts[2]) / MB if parts[2] != "-" else None,
                       float(parts[3]), float(parts[4]) if parts[4] != "-" else None)
            except ValueError:
                continue
            with self._lock:
                self.samples.append(rec)

    @property
    def alive(self) -> bool:
        return self._proc.poll() is None and bool(self.samples)

    def window(self, t0: float, t1: float) -> list[tuple[float, float, float | None, float, float | None]]:
        # Wait (outside the timed region) for the first sample after the window closes.
        deadline = time.time() + max(1.0, 5 * self.interval)
        while time.time() < deadline and self._proc.poll() is None:
            with self._lock:
                if self.samples and self.samples[-1][0] >= t1:
                    break
            time.sleep(self.interval / 2)
        with self._lock:
            return [s for s in self.samples if t0 <= s[0] <= t1]

    def close(self) -> None:
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()


@contextmanager
def measured(proc: psutil.Process | None = None, monitor: ProcessMonitor | None = None,
             *, with_snapshots: bool = True) -> Iterator[dict[str, Any]]:
    """Measure wall time and process CPU time around a block; memory peaks come from ``monitor``.

    Snapshots before/after (including the slower USS read) are taken outside the timed region.
    ``proc`` may be another process (API server); its CPU time is read the same way.
    """
    proc = proc or psutil.Process()
    result: dict[str, Any] = {}
    result["mem_before"] = memory_snapshot(proc) if with_snapshots else {}
    avail0 = psutil.virtual_memory().available
    faults0 = getattr(proc.memory_info(), "num_page_faults", None)  # Windows only (soft + hard faults)
    cpu0 = proc.cpu_times()
    w0 = time.time()
    t0 = time.perf_counter()
    try:
        yield result
    finally:
        wall = time.perf_counter() - t0
        w1 = time.time()
        cpu1 = proc.cpu_times()
        result["latency_s"] = wall
        busy = (cpu1.user - cpu0.user) + (cpu1.system - cpu0.system)
        result["process_cpu_time_s"] = round(busy, 4)
        logical = psutil.cpu_count(logical=True) or 1
        if wall > 0:
            result["process_cpu_util_pct"] = round(100.0 * busy / wall, 1)  # 100% = one logical core
            result["process_cpu_util_pct_of_machine"] = round(100.0 * busy / wall / logical, 1)
        faults1 = getattr(proc.memory_info(), "num_page_faults", None)
        result["page_faults"] = (faults1 - faults0) if faults0 is not None and faults1 is not None else None
        avail1 = psutil.virtual_memory().available
        result["system_available_mb_min_edge"] = round(min(avail0, avail1) / MB, 1)
        result["mem_after"] = memory_snapshot(proc) if with_snapshots else {}
        samples = monitor.window(w0, w1) if monitor is not None else []
        sys_cpu = [s[3] for s in samples]
        result["system_cpu_util_pct_mean"] = round(sum(sys_cpu) / len(sys_cpu), 1) if sys_cpu else None
        rss = [s[1] for s in samples] + [v for v in (result["mem_before"].get("rss_mb"), result["mem_after"].get("rss_mb")) if v is not None]
        uss = [s[2] for s in samples if s[2] is not None] + [v for v in (result["mem_before"].get("uss_mb"), result["mem_after"].get("uss_mb")) if v is not None]
        result["peak_rss_mb_sampled"] = round(max(rss), 2) if rss else None
        result["peak_uss_mb_sampled"] = round(max(uss), 2) if uss else None
        result["rss_samples"] = len(samples)
        result["uss_samples"] = sum(1 for s in samples if s[2] is not None)
        reads = [s[4] for s in samples if s[4] is not None]
        result["uss_read_s_mean"] = round(sum(reads) / len(reads), 4) if reads else None


def describe(values: list[float]) -> dict[str, Any]:
    """Descriptive statistics; fields that need more data are None with a reason."""
    vals = [float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "median": None, "std": None, "p95": None, "min": None, "max": None,
                "na_reason": "no successful measured requests"}
    vals.sort()
    mean = sum(vals) / n
    median = vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2
    out: dict[str, Any] = {"n": n, "mean": mean, "median": median, "min": vals[0], "max": vals[-1]}
    if n > 1:
        out["std"] = math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1))  # sample std (ddof=1)
        # Linear interpolation between closest ranks (numpy's default 'linear' method).
        pos = 0.95 * (n - 1)
        lo, hi = int(math.floor(pos)), int(math.ceil(pos))
        out["p95"] = vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)
        if n < 20:
            out["p95_note"] = f"p95 from n={n} requests is interpolated near the maximum; treat as indicative"
    else:
        out["std"] = None
        out["p95"] = None
        out["na_reason"] = "std and p95 need at least 2 successful measured requests"
    return out
