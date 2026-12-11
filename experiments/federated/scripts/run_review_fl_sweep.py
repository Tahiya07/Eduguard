#!/usr/bin/env python
"""Review-protocol federated Bloom sweeps (simulated Figshare partitions).

Implements the one-factor / multi-seed grid suggested by the EduGuard review:
  algorithms: fedavg | fedprox | scaffold
  clients:    5, 8, 10, 20
  Dirichlet:  alpha in {0.1, 0.3, 0.5, 1.0} under non_iid_label
  local n:    30, 50, 100, 200 (via --max-samples-per-client)
  rounds:     20 or 50
  seeds:      >=5 (default 42,43,44,45,46)

All runs call ``python -m training.federated.simulation`` and are labelled simulated.
Metrics (accuracy, macro-F1, QWK, ECE) are written into each results JSON by the simulator.
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.paths import ARTIFACTS_FEDERATED, ROOT  # noqa: E402

DEFAULT_SEEDS = (42, 43, 44, 45, 46)
DEFAULT_CLIENTS = (5, 8, 10, 20)
DEFAULT_ALPHAS = (0.1, 0.3, 0.5, 1.0)
DEFAULT_LOCAL_N = (30, 50, 100, 200)
ALGORITHMS = ("fedavg", "fedprox", "scaffold")


@dataclass(frozen=True)
class SweepJob:
    algorithm: str
    partition: str
    alpha: float
    clients: int
    rounds: int
    seed: int
    max_samples_per_client: int
    local_epochs: float
    prox_mu: float
    factor: str

    @property
    def tag(self) -> str:
        parts = [
            "review",
            self.factor,
            self.algorithm,
            "iid" if self.partition == "iid" else f"noniid_a{self.alpha:g}",
            f"c{self.clients}",
            f"r{self.rounds}",
            f"s{self.seed}",
        ]
        if self.max_samples_per_client > 0:
            parts.append(f"n{self.max_samples_per_client}")
        return "_".join(parts)

    def to_cmd(self, python_exe: str, *, fresh: bool = False) -> list[str]:
        adapter = ARTIFACTS_FEDERATED / "models" / f"qwen_bloom_federated0.5B_{self.tag}"
        results = ARTIFACTS_FEDERATED / "results" / f"federated_lora_{self.tag}.json"
        cmd = [
            python_exe,
            "-m",
            "training.federated.simulation",
            "--clients",
            str(self.clients),
            "--rounds",
            str(self.rounds),
            "--local-epochs",
            str(self.local_epochs),
            "--algorithm",
            self.algorithm,
            "--prox-mu",
            str(self.prox_mu),
            "--partition",
            self.partition,
            "--alpha",
            str(self.alpha),
            "--seed",
            str(self.seed),
            "--max-samples-per-client",
            str(self.max_samples_per_client),
            "--experiment-tag",
            self.tag,
            "--global-adapter",
            str(adapter),
            "--results-json",
            str(results),
            "--save-best-checkpoint",
            "--label-mode",
            "ground_truth",
        ]
        # Default: omit --fresh so simulation auto-resumes from round_checkpoint.json
        # after a crash/shutdown. Pass --fresh only when the sweep is explicitly restarted.
        if fresh:
            cmd.append("--fresh")
        else:
            cmd.append("--resume")
        return cmd


def _base(
    *,
    algorithm: str = "fedavg",
    partition: str = "iid",
    alpha: float = 0.5,
    clients: int = 8,
    rounds: int = 20,
    seed: int = 42,
    max_samples_per_client: int = 0,
    local_epochs: float = 3.0,
    prox_mu: float = 0.01,
    factor: str = "base",
) -> SweepJob:
    return SweepJob(
        algorithm=algorithm,
        partition=partition,
        alpha=alpha,
        clients=clients,
        rounds=rounds,
        seed=seed,
        max_samples_per_client=max_samples_per_client,
        local_epochs=local_epochs,
        prox_mu=prox_mu,
        factor=factor,
    )


def build_jobs(profile: str, seeds: tuple[int, ...], rounds: int) -> list[SweepJob]:
    jobs: list[SweepJob] = []

    if profile == "smoke":
        jobs.append(
            _base(
                algorithm="fedavg",
                clients=2,
                rounds=1,
                seed=seeds[0],
                max_samples_per_client=30,
                local_epochs=1.0,
                factor="smoke",
            )
        )
        jobs.append(
            _base(
                algorithm="scaffold",
                clients=2,
                rounds=1,
                seed=seeds[0],
                max_samples_per_client=30,
                local_epochs=1.0,
                factor="smoke",
            )
        )
        return jobs

    if profile == "one_factor":
        # Hold others at paper defaults: 8 clients, IID or alpha=0.5, full shard, 20 rounds.
        for seed in seeds:
            for algorithm in ALGORITHMS:
                jobs.append(
                    _base(
                        algorithm=algorithm,
                        partition="iid",
                        clients=8,
                        rounds=rounds,
                        seed=seed,
                        factor="algo_iid",
                    )
                )
            for clients in DEFAULT_CLIENTS:
                jobs.append(
                    _base(
                        algorithm="fedprox",
                        partition="iid",
                        clients=clients,
                        rounds=rounds,
                        seed=seed,
                        factor="clients",
                    )
                )
            for alpha in DEFAULT_ALPHAS:
                for algorithm in ALGORITHMS:
                    jobs.append(
                        _base(
                            algorithm=algorithm,
                            partition="non_iid_label",
                            alpha=alpha,
                            clients=8,
                            rounds=rounds,
                            seed=seed,
                            factor="alpha",
                        )
                    )
            for n in DEFAULT_LOCAL_N:
                jobs.append(
                    _base(
                        algorithm="fedprox",
                        partition="iid",
                        clients=8,
                        rounds=rounds,
                        seed=seed,
                        max_samples_per_client=n,
                        factor="local_n",
                    )
                )
        return jobs

    if profile == "rounds":
        for seed in seeds:
            for algorithm in ALGORITHMS:
                for r in (20, 50):
                    jobs.append(
                        _base(
                            algorithm=algorithm,
                            partition="non_iid_label",
                            alpha=0.5,
                            clients=8,
                            rounds=r,
                            seed=seed,
                            factor="rounds",
                        )
                    )
        return jobs

    if profile == "core":
        # Review-minimum publishable grid: 3 algos × IID + non-IID α={0.1,0.3,0.5,1.0} × 5 seeds × 20 rounds.
        for seed in seeds:
            for algorithm in ALGORITHMS:
                jobs.append(
                    _base(
                        algorithm=algorithm,
                        partition="iid",
                        clients=8,
                        rounds=rounds,
                        seed=seed,
                        factor="core",
                    )
                )
                for alpha in DEFAULT_ALPHAS:
                    jobs.append(
                        _base(
                            algorithm=algorithm,
                            partition="non_iid_label",
                            alpha=alpha,
                            clients=8,
                            rounds=rounds,
                            seed=seed,
                            factor="core",
                        )
                    )
        return jobs

    if profile == "full":
        # Cartesian product — expensive. Prefer one_factor / core unless GPU time is available.
        for seed, algorithm, clients, alpha, n in itertools.product(
            seeds, ALGORITHMS, DEFAULT_CLIENTS, DEFAULT_ALPHAS, DEFAULT_LOCAL_N
        ):
            jobs.append(
                _base(
                    algorithm=algorithm,
                    partition="non_iid_label",
                    alpha=alpha,
                    clients=clients,
                    rounds=rounds,
                    seed=seed,
                    max_samples_per_client=n,
                    factor="full",
                )
            )
            jobs.append(
                _base(
                    algorithm=algorithm,
                    partition="iid",
                    clients=clients,
                    rounds=rounds,
                    seed=seed,
                    max_samples_per_client=n,
                    factor="full",
                )
            )
        return jobs

    raise SystemExit(f"unknown profile: {profile}")


def _already_done(job: SweepJob) -> bool:
    path = ARTIFACTS_FEDERATED / "results" / f"federated_lora_{job.tag}.json"
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return bool(payload.get("final_test_metrics")) or payload.get("status") == "EXECUTED"


def _write_manifest(path: Path, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        choices=("smoke", "one_factor", "rounds", "core", "full"),
        default="core",
        help="smoke=sanity; core=review-minimum; one_factor=review sweeps; rounds=20 vs 50; full=cartesian",
    )
    parser.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    parser.add_argument("--rounds", type=int, default=20, help="Used by core/one_factor/full (default 20)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--resume",
        dest="resume",
        action="store_true",
        default=True,
        help="Skip finished jobs and continue unfinished ones from round_checkpoint (default)",
    )
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Re-run jobs even when results JSON already exists (still resumes mid-round unless --fresh)",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Discard round checkpoints and restart each job from round 1",
    )
    parser.add_argument(
        "--job-retries",
        type=int,
        default=3,
        help="On failure, re-run the SAME job this many times (resume continues mid-round; default 3)",
    )
    parser.add_argument(
        "--fail-fast",
        dest="fail_fast",
        action="store_true",
        default=True,
        help="Stop the sweep after a job still fails after retries (default; unfinished jobs stay resumable)",
    )
    parser.add_argument(
        "--no-fail-fast",
        dest="fail_fast",
        action="store_false",
        help="After retries, skip to the next job instead of stopping the sweep",
    )
    parser.add_argument("--only-algorithm", choices=ALGORITHMS + ("all",), default="all")
    parser.add_argument("--limit", type=int, default=0, help="Run at most N jobs (0 = all)")
    parser.add_argument(
        "--manifest-out",
        default=str(ARTIFACTS_FEDERATED / "results" / "review_fl_sweep_manifest.json"),
    )
    args = parser.parse_args()

    seeds = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())
    if len(seeds) < 1:
        raise SystemExit("need at least one seed")

    jobs = build_jobs(args.profile, seeds, args.rounds)
    if args.only_algorithm != "all":
        jobs = [j for j in jobs if j.algorithm == args.only_algorithm]
    if args.limit > 0:
        jobs = jobs[: args.limit]

    out = Path(args.manifest_out)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "profile": args.profile,
        "seeds": list(seeds),
        "rounds": args.rounds,
        "resume": bool(args.resume),
        "fresh": bool(args.fresh),
        "job_retries": int(args.job_retries),
        "fail_fast": bool(args.fail_fast),
        "simulation_note": "Simulated Figshare partitions only; not multi-institution FL.",
        "checkpoint_note": (
            "Unfinished jobs continue from artifacts/federated/runs/<tag>/round_checkpoint.json "
            "unless --fresh is set. Finished results are skipped when resume is on. "
            "A failed job is retried in place (same tag) before fail-fast stops the sweep."
        ),
        "n_jobs": len(jobs),
        "jobs": [],
        "summary": {
            "executed": 0,
            "skipped": 0,
            "failed": 0,
            "dry_run": bool(args.dry_run),
        },
    }

    py = sys.executable
    executed = 0
    skipped = 0
    failed = 0

    def _persist() -> None:
        manifest["updated_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["summary"] = {
            "executed": executed,
            "skipped": skipped,
            "failed": failed,
            "dry_run": bool(args.dry_run),
        }
        _write_manifest(out, manifest)

    # Persist empty/partial manifest immediately so a shutdown mid-sweep is recoverable.
    _persist()

    for job in jobs:
        entry = {"tag": job.tag, "spec": asdict(job), "cmd": job.to_cmd(py, fresh=bool(args.fresh))}
        if args.resume and not args.fresh and _already_done(job):
            entry["status"] = "skipped_existing"
            skipped += 1
            manifest["jobs"].append(entry)
            print(f"[review-fl] skip existing {job.tag}")
            _persist()
            continue
        print(f"[review-fl] {job.tag}")
        print("[review-fl]", " ".join(entry["cmd"]))
        if args.dry_run:
            entry["status"] = "dry_run"
            manifest["jobs"].append(entry)
            _persist()
            continue

        attempts = max(1, int(args.job_retries) + 1)
        last_rc = 0
        ok = False
        for attempt in range(1, attempts + 1):
            # Never pass --fresh on retries; mid-round checkpoint must be kept.
            cmd = job.to_cmd(py, fresh=bool(args.fresh) and attempt == 1)
            entry["cmd"] = cmd
            if attempt > 1:
                print(
                    f"[review-fl] retrying SAME job {job.tag} "
                    f"(attempt {attempt}/{attempts}; resumes from round_checkpoint)",
                    flush=True,
                )
                print("[review-fl]", " ".join(cmd), flush=True)
            try:
                subprocess.run(cmd, cwd=str(ROOT), check=True)
                ok = True
                break
            except subprocess.CalledProcessError as exc:
                last_rc = int(exc.returncode)
                print(
                    f"[review-fl] job failed {job.tag} exit={last_rc} "
                    f"(attempt {attempt}/{attempts})",
                    flush=True,
                )

        if ok:
            entry["status"] = "ok"
            entry["attempts"] = attempt
            executed += 1
            manifest["jobs"].append(entry)
            _persist()
            continue

        entry["status"] = "failed"
        entry["returncode"] = last_rc
        entry["attempts"] = attempts
        failed += 1
        manifest["jobs"].append(entry)
        _persist()
        if args.fail_fast:
            print(
                f"[review-fl] fail-fast: stopping sweep after {job.tag}. "
                "Re-run the same command to resume this job from its round_checkpoint; "
                "later jobs were not started.",
                flush=True,
            )
            break

    print(f"[review-fl] manifest -> {out}")
    print(json.dumps(manifest["summary"], indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
