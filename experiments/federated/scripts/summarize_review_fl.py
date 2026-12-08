#!/usr/bin/env python
"""Aggregate review FL sweep result JSONs into a CSV/markdown summary with mean±std over seeds."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.paths import ARTIFACTS_FEDERATED  # noqa: E402

METRICS = (
    "accuracy",
    "macro_f1",
    "quadratic_weighted_kappa",
    "ece",
)


def _mean_std(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return float("nan"), float("nan")
    mean = sum(vals) / len(vals)
    if len(vals) == 1:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
    return mean, math.sqrt(var)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-glob",
        default=str(ARTIFACTS_FEDERATED / "results" / "federated_lora_review_*.json"),
    )
    parser.add_argument(
        "--out-csv",
        default=str(ARTIFACTS_FEDERATED / "results" / "review_fl_summary.csv"),
    )
    parser.add_argument(
        "--out-md",
        default=str(ARTIFACTS_FEDERATED / "results" / "review_fl_summary.md"),
    )
    args = parser.parse_args()

    root = Path(args.results_glob)
    parent = root.parent
    pattern = root.name
    paths = sorted(parent.glob(pattern))
    if not paths:
        print(f"no results matched {args.results_glob}")
        return 1

    rows = []
    groups: dict[tuple, list[dict]] = defaultdict(list)

    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        metrics = payload.get("best_test_metrics") or payload.get("final_test_metrics") or {}
        cfg = payload.get("config") or payload.get("experiment_metadata") or {}
        # Prefer explicit fields from report
        algorithm = cfg.get("algorithm") or payload.get("algorithm")
        partition = cfg.get("partition") or payload.get("partition_strategy")
        alpha = cfg.get("dirichlet_alpha")
        if alpha is None:
            alpha = payload.get("dirichlet_alpha")
        clients = cfg.get("num_clients") or payload.get("num_clients")
        rounds = cfg.get("rounds") or payload.get("rounds")
        seed = cfg.get("seed") or payload.get("seed")
        max_n = cfg.get("max_samples_per_client") or 0
        tag = payload.get("setting_tag") or path.stem.replace("federated_lora_", "")

        # Parse factor from review tag if present
        factor = "unknown"
        m = re.match(r"review_([^_]+)_", tag)
        if m:
            factor = m.group(1)

        row = {
            "tag": tag,
            "factor": factor,
            "algorithm": algorithm,
            "partition": partition,
            "alpha": alpha,
            "clients": clients,
            "rounds": rounds,
            "seed": seed,
            "max_samples_per_client": max_n,
            "path": str(path),
        }
        for key in METRICS:
            row[key] = metrics.get(key)
        rows.append(row)

        key = (
            factor,
            algorithm,
            partition,
            None if partition == "iid" else alpha,
            clients,
            rounds,
            max_n,
        )
        groups[key].append(row)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Review FL summary (simulated)",
        "",
        f"Runs matched: **{len(rows)}**",
        "",
        "| factor | algo | partition | alpha | clients | rounds | n | seeds | accuracy | macro-F1 | QWK | ECE |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---|---|---|",
    ]
    for key, group in sorted(groups.items(), key=lambda kv: str(kv[0])):
        factor, algorithm, partition, alpha, clients, rounds, max_n = key
        seed_n = len({g.get("seed") for g in group})
        cells = []
        for metric in METRICS:
            vals = [float(g[metric]) for g in group if g.get(metric) is not None]
            mean, std = _mean_std(vals)
            cells.append(f"{mean:.4f}±{std:.4f}" if vals else "n/a")
        lines.append(
            f"| {factor} | {algorithm} | {partition} | {alpha if alpha is not None else '-'} | "
            f"{clients} | {rounds} | {max_n or '-'} | {seed_n} | "
            + " | ".join(cells)
            + " |"
        )

    out_md = Path(args.out_md)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out_csv}")
    print(f"wrote {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
