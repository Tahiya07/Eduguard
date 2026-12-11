#!/usr/bin/env python
"""Simulate federated Qwen2.5-0.5B Bloom LoRA training (FedAvg / FedProx / SCAFFOLD)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from training.paths import (
    ARTIFACTS_FEDERATED,
    BUNDLES_DIR,
    ROOT,
    RUNS_DIR,
    UPDATES_DIR,
)
from training.federated.checkpoint import resolve_round_resume, write_round_checkpoint
from training.federated.config import (
    BLOOM_LABELS,
    DEFAULT_PROX_MU,
    FederatedLoraConfig,
    SUPPORTED_ALGORITHMS,
    effective_prox_mu,
    make_peft_lora_config,
    setting_tag,
)
from training.federated.partition import client_label_distributions, partition_csv
from training.federated.dp import load_dp_lock, resolve_dp_lock_path
from training.federated.dp_training import compose_federated_privacy_report, normalize_dp_mode
from training.federated.best_checkpoint import (
    best_adapter_dir,
    maybe_save_best_checkpoint,
    pick_best_history_round,
)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.federated.run_integrity import (  # noqa: E402
    config_hash,
    dataset_hashes,
    git_revision,
)
from training.federated.communication import (
    accumulate_communication,
    require_bundle_communication,
    require_result_communication,
    require_round_communication,
)
from training.federated.execution_stats import summarize_round_bundles
from training.federated.result_report import build_federated_result_report  # noqa: E402
from training.federated.transport import load_bundle  # noqa: E402

CLIENT_MODULE = "training.federated.client"
SERVER_MODULE = "training.federated.server"


def internal_module_cmd(python_exe: str, module: str, *args: str) -> list[str]:
    """Build a package-safe subprocess command for an in-repo training module."""
    return [python_exe, "-m", module, *args]


def _client_env() -> dict[str, str]:
    """Child env that avoids intermittent Windows import/compile crashes."""
    env = os.environ.copy()
    env.setdefault("TORCHDYNAMO_DISABLE", "1")
    env.setdefault("TORCH_COMPILE_DISABLE", "1")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    return env


def _run(
    cmd: list[str],
    *,
    timeout_seconds: float | None = None,
    retries: int = 4,
) -> None:
    """Run a client command with a timeout and terminate its entire process tree.

    Windows venv launchers can spawn a second Python process, so killing only the
    launcher may leave the actual training process orphaned.

    ``retries`` re-runs on non-zero exit to absorb intermittent import crashes
    (``re``/urllib3/scipy/torch) seen after long multi-round GPU runs.
    """
    attempts = max(1, int(retries) + 1)
    last_error: subprocess.CalledProcessError | None = None
    for attempt in range(1, attempts + 1):
        print("[sim]", " ".join(cmd), flush=True)
        proc = subprocess.Popen(cmd, cwd=str(ROOT), env=_client_env())
        try:
            return_code = proc.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            print(
                f"[sim] subprocess timed out after {timeout_seconds}s; terminating pid={proc.pid}",
                flush=True,
            )
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
            else:
                proc.kill()
                proc.wait()
            raise
        if return_code == 0:
            return
        last_error = subprocess.CalledProcessError(return_code, cmd)
        if attempt < attempts:
            backoff = min(30.0, 2.0 * attempt)
            print(
                f"[sim] client exit={return_code}; retrying "
                f"(attempt {attempt + 1}/{attempts}) after {backoff:.0f}s",
                flush=True,
            )
            time.sleep(backoff)
            continue
        raise last_error


def _write_round_failure(
    run_dir: Path,
    *,
    round_idx: int,
    client_id: str | None,
    error: str,
) -> None:
    payload = {
        "round": int(round_idx),
        "status": "FAILED",
        "failed_client": client_id,
        "error": error,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "round_failure.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _clear_round_failure(run_dir: Path) -> None:
    failure_path = run_dir / "round_failure.json"
    if failure_path.is_file():
        failure_path.unlink()


def _mb(num_bytes: int | float) -> float:
    return round(float(num_bytes) / (1024.0 * 1024.0), 4)


def _parse_server_summary(stdout: str) -> dict:
    marker = "EDUGUARD_SERVER_SUMMARY_JSON"
    if marker in stdout:
        text = stdout.split(marker, 1)[1].strip()
        return json.loads(text)
    start = stdout.rfind("{")
    if start >= 0:
        return json.loads(stdout[start:])
    return {}


def _initialize_random_global_adapter(config: FederatedLoraConfig, global_dir: Path) -> None:
    """Create one seeded random adapter shared by every client and the server.

    Saving a single initialization prevents clients and the server from independently
    initializing LoRA/head parameters before the first round, which would make their
    first-round parameter deltas inconsistent.
    """
    import torch
    from peft import get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(int(config.seed))
    tokenizer = AutoTokenizer.from_pretrained(config.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForSequenceClassification.from_pretrained(
        config.base_model,
        num_labels=len(BLOOM_LABELS),
        trust_remote_code=True,
        torch_dtype=torch.float32,
    )
    base.config.pad_token_id = tokenizer.pad_token_id
    model = get_peft_model(base, make_peft_lora_config(config))
    global_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(global_dir)
    tokenizer.save_pretrained(global_dir)
    del model, base
    print(f"[sim] initialized shared random global adapter with seed={config.seed} -> {global_dir}")


def _load_centralized_optimizer_steps() -> int | None:
    candidates = [
        ROOT / "results" / "bloom_lora_eval_0.5B.json",
        ROOT / "artifacts" / "evaluation" / "bloom_centralized_eval.json",
    ]
    for path in candidates:
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        steps = payload.get("optimizer_steps") or payload.get("training_steps")
        if steps is not None:
            return int(steps)
    return None


def _evaluate_global(global_dir: Path, eval_csv: Path, cfg: FederatedLoraConfig) -> dict:
    import pandas as pd

    from bloom_eval_metrics import evaluate_predictions
    from predict_bloom import BLOOM_LABELS as LABEL_LIST
    from predict_bloom import QwenBloomPredictor
    from sklearn.metrics import confusion_matrix
    from training.federated.config import BLOOM_LABELS

    df = pd.read_csv(eval_csv).dropna(subset=[cfg.text_col, cfg.label_col])
    df = df[df[cfg.label_col].isin(BLOOM_LABELS)]
    predictor = QwenBloomPredictor(
        model_dir=str(global_dir),
        base_model=cfg.base_model,
        prefer_merged=False,
        model_size="0.5b",
    )
    label2id = {lab: i for i, lab in enumerate(LABEL_LIST)}
    y_true, y_pred, confidences = [], [], []
    for _, row in df.iterrows():
        out = predictor.predict(str(row[cfg.text_col]))
        y_true.append(label2id[str(row[cfg.label_col])])
        y_pred.append(label2id[out["prediction"]])
        confidences.append(float(out["confidence"]))
    metrics = evaluate_predictions(y_true, y_pred, confidences=confidences, bootstrap_samples=0)
    return {
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "per_class": metrics.get("per_class"),
        "quadratic_weighted_kappa": metrics.get("quadratic_weighted_kappa"),
        "within_one_level_accuracy": metrics.get("within_one_level_accuracy"),
        "severe_error_rate": metrics.get("severe_error_rate"),
        "ece": metrics.get("ece"),
        "n_eval": len(y_true),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Federated Bloom LoRA simulation.")
    parser.add_argument("--clients", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--local-epochs", type=float, default=3.0)
    parser.add_argument(
        "--client-timeout-seconds",
        type=float,
        default=1800.0,
        help="Maximum wall time per client subprocess (default: 1800 seconds; 0 disables timeout).",
    )
    parser.add_argument("--max-samples-per-client", type=int, default=0)
    parser.add_argument("--clip-norm", type=float, default=1.0)
    parser.add_argument("--train-csv", default=str(ROOT / "data" / "figshare_bloom_v1_train.csv"))
    parser.add_argument("--test-csv", default=str(ROOT / "data" / "figshare_bloom_v1_test.csv"))
    parser.add_argument("--eval-csv", default=str(ROOT / "data" / "figshare_bloom_v1_val.csv"))
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--algorithm", choices=SUPPORTED_ALGORITHMS, default="fedavg")
    parser.add_argument("--prox-mu", type=float, default=DEFAULT_PROX_MU)
    parser.add_argument("--partition", choices=("iid", "non_iid_label", "hash"), default="iid")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--label-mode",
        choices=("ground_truth",),
        default="ground_truth",
        help="Simulation label source. Review FL uses ground-truth Figshare labels on simulated clients.",
    )
    parser.add_argument("--global-adapter", default=None)
    parser.add_argument("--results-json", default=None)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from round_checkpoint.json when present (also auto-detected)",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore checkpoint and restart training from round 1",
    )
    parser.add_argument("--eval-each-round", action="store_true", default=True)
    parser.add_argument("--no-eval-each-round", action="store_true")
    parser.add_argument("--from-scratch", action="store_true", default=True)
    parser.add_argument("--allow-central-seed", action="store_true")
    parser.add_argument("--init-adapter", default=None)
    parser.add_argument(
        "--experiment-tag",
        default=None,
        help="Unique run tag for model/results paths (default: derived from algorithm/partition)",
    )
    parser.add_argument(
        "--aggregation-diagnostics",
        action="store_true",
        help="Emit one-round LoRA/score-head update norm diagnostics",
    )
    parser.add_argument("--enable-dp", action="store_true", help="Client DP-SGD (requires Phase 2A lock).")
    parser.add_argument(
        "--dp-scope",
        default="auto",
        choices=("auto", "full", "score-head-only"),
        help="Which dp_bloom_*_validated_v1.json lock to use.",
    )
    parser.add_argument("--dp-noise-multiplier", type=float, default=1.0)
    parser.add_argument("--dp-delta", type=float, default=1e-5)
    parser.add_argument(
        "--save-best-checkpoint",
        action="store_true",
        help="Copy global adapter to {global_adapter}_best when validation accuracy improves.",
    )
    args = parser.parse_args()

    dp_lock = None
    dp_lock_path = None
    if args.enable_dp:
        dp_lock_path = resolve_dp_lock_path(args.dp_scope)
        dp_lock = load_dp_lock(args.dp_scope)
        print(f"[sim] DP enabled via lock {dp_lock_path} (mode={normalize_dp_mode(dp_lock.get('dp_mode'))})")

    t0 = time.time()
    eval_each_round = bool(args.eval_each_round) and not bool(args.no_eval_each_round)
    tag = args.experiment_tag or setting_tag(
        algorithm=args.algorithm, partition=args.partition, alpha=args.alpha
    )
    # Include clients / seed / max-samples in default tag when they differ from paper defaults
    # so review sweeps do not overwrite each other.
    tag_bits = [tag]
    if int(args.clients) != 8:
        tag_bits.append(f"c{int(args.clients)}")
    if int(args.seed) != 42:
        tag_bits.append(f"s{int(args.seed)}")
    if int(args.max_samples_per_client) > 0:
        tag_bits.append(f"n{int(args.max_samples_per_client)}")
    if int(args.rounds) not in (5, 20) or args.experiment_tag is None:
        if args.experiment_tag is None and int(args.rounds) != 5:
            tag_bits.append(f"r{int(args.rounds)}")
    if args.experiment_tag is None and len(tag_bits) > 1:
        tag = "_".join(tag_bits)
    default_adapter = ARTIFACTS_FEDERATED / "models" / f"qwen_bloom_federated0.5B_{tag}"
    global_dir = Path(args.global_adapter) if args.global_adapter else default_adapter
    results_path = (
        Path(args.results_json)
        if args.results_json
        else ARTIFACTS_FEDERATED / "results" / f"federated_lora_{tag}.json"
    )

    locked = {
        (ROOT / "models" / "qwen_bloom_trained0.5B").resolve(),
        (ROOT / "models" / "qwen_bloom_merged0.5B").resolve(),
        (ROOT / "results" / "bloom_lora_eval_0.5B.json").resolve(),
    }
    if global_dir.resolve() in locked or results_path.resolve() in locked:
        raise SystemExit(f"Refusing to overwrite locked centralized path: {global_dir} / {results_path}")

    cfg = FederatedLoraConfig(
        base_model=args.base_model,
        num_clients=args.clients,
        rounds=args.rounds,
        local_epochs=args.local_epochs,
        max_samples_per_client=args.max_samples_per_client,
        clip_norm=args.clip_norm,
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        global_adapter_dir=str(global_dir),
        algorithm=args.algorithm,
        prox_mu=effective_prox_mu(args.algorithm, args.prox_mu),
        partition=args.partition,
        dirichlet_alpha=args.alpha,
        seed=args.seed,
        from_scratch=not args.allow_central_seed,
    )

    run_dir = RUNS_DIR / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    scaffold_dir = run_dir / "scaffold_controls"
    scaffold_c_global = global_dir / "scaffold_c_global.pt"
    if args.algorithm == "scaffold":
        scaffold_dir.mkdir(parents=True, exist_ok=True)
    config_json = run_dir / "config.json"
    config_payload = cfg.to_dict()
    config_payload["simulation_label"] = "simulated_figshare_partition"
    config_payload["label_mode"] = args.label_mode
    if args.algorithm == "scaffold":
        config_payload["scaffold_c_global"] = str(scaffold_c_global)
        config_payload["scaffold_controls_dir"] = str(scaffold_dir)
    if args.enable_dp and dp_lock:
        config_payload["differential_privacy"] = {
            "enabled": True,
            "dp_scope": args.dp_scope,
            "dp_mode": normalize_dp_mode(dp_lock.get("dp_mode")),
            "noise_multiplier": float(args.dp_noise_multiplier),
            "delta": float(args.dp_delta),
            "lock_path": str(dp_lock_path),
            "locked_procedure": dp_lock.get("locked_procedure"),
        }
    if args.save_best_checkpoint:
        config_payload["save_best_checkpoint"] = True
        config_payload["best_adapter_dir"] = str(best_adapter_dir(global_dir))
    config_json.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")
    cfg_hash = config_hash(cfg.to_dict())
    round_ckpt_path = run_dir / "round_checkpoint.json"

    if args.fresh and round_ckpt_path.is_file():
        round_ckpt_path.unlink()
        _clear_round_failure(run_dir)
        print(f"[sim] --fresh: removed checkpoint {round_ckpt_path}")
        best_path = best_adapter_dir(global_dir)
        if best_path.is_dir():
            shutil.rmtree(best_path)
            print(f"[sim] --fresh: removed best adapter {best_path}")

    resume_state = resolve_round_resume(
        round_ckpt_path,
        config_hash=cfg_hash,
        configured_rounds=int(cfg.rounds),
        resume_requested=bool(args.resume),
        fresh_requested=bool(args.fresh),
    )
    start_round = resume_state.start_round
    history = resume_state.history
    total_upload = resume_state.total_upload
    total_download = resume_state.total_download
    trainable_parameters = resume_state.trainable_parameters
    trainable_param_breakdown = resume_state.trainable_param_breakdown
    adapter_bytes = resume_state.adapter_bytes
    best_checkpoint = resume_state.best_checkpoint
    if args.save_best_checkpoint and best_checkpoint is None and history:
        picked = pick_best_history_round(history)
        if picked is not None:
            best_checkpoint = {
                "best_round": int(picked.get("round") or 0),
                "best_val_metrics": {
                    k: picked.get(k)
                    for k in (
                        "accuracy",
                        "macro_f1",
                        "quadratic_weighted_kappa",
                        "within_one_level_accuracy",
                        "severe_error_rate",
                        "ece",
                        "n_eval",
                    )
                    if picked.get(k) is not None
                },
                "best_adapter_path": str(best_adapter_dir(global_dir)),
            }
    start_time_iso = resume_state.start_time or datetime.now(timezone.utc).isoformat()

    if resume_state.should_resume and not resume_state.training_complete:
        print(
            f"[sim] resuming from round {start_round} "
            f"(checkpoint {round_ckpt_path}, last_completed={resume_state.last_completed_round})"
        )
    elif resume_state.training_complete:
        print(
            f"[sim] checkpoint shows all {cfg.rounds} rounds complete; "
            "skipping training and writing final report only"
        )

    if global_dir.exists() and not resume_state.should_resume and not args.skip_train:
        print(f"[sim] fresh start: clearing existing global adapter at {global_dir}")
        shutil.rmtree(global_dir)
    global_dir.mkdir(parents=True, exist_ok=True)

    if args.init_adapter and not args.allow_central_seed:
        raise SystemExit("Refusing --init-adapter without --allow-central-seed")
    if args.init_adapter and args.allow_central_seed and not args.skip_train:
        src = Path(args.init_adapter)
        if not (src / "adapter_config.json").is_file():
            raise FileNotFoundError(f"--init-adapter not found: {src}")
        for item in src.iterdir():
            if item.is_file():
                shutil.copy2(item, global_dir / item.name)
        print(f"[sim] ABLATION: seeded global adapter from {src}")

    if not args.skip_train and not (global_dir / "adapter_config.json").is_file():
        _initialize_random_global_adapter(cfg, global_dir)

    for d in (UPDATES_DIR, BUNDLES_DIR):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    parts = partition_csv(
        cfg.train_csv,
        num_clients=cfg.num_clients,
        text_col=cfg.text_col,
        label_col=cfg.label_col,
        max_per_client=cfg.max_samples_per_client,
        strategy=cfg.partition,
        dirichlet_alpha=cfg.dirichlet_alpha,
        seed=cfg.seed,
    )
    partition_meta = {
        "dataset": cfg.train_csv,
        "dataset_hashes": dataset_hashes(),
        "seed": cfg.seed,
        "partition": cfg.partition,
        "dirichlet_alpha": cfg.dirichlet_alpha if cfg.partition == "non_iid_label" else None,
        "num_clients": cfg.num_clients,
        "client_sizes": {cid: int(len(frame)) for cid, frame in parts.items()},
        "client_label_distribution": client_label_distributions(parts, cfg.label_col),
        "config_hash": cfg_hash,
    }
    (run_dir / "partition.json").write_text(json.dumps(partition_meta, indent=2), encoding="utf-8")
    label_mix = client_label_distributions(parts, cfg.label_col)
    (run_dir / "client_label_distribution.json").write_text(
        json.dumps(label_mix, indent=2), encoding="utf-8"
    )

    client_csvs: dict[str, Path] = {}
    dp_local_epsilons: list[float] = []
    for client_id, frame in parts.items():
        path = UPDATES_DIR / f"{client_id}.csv"
        frame[[cfg.text_col, cfg.label_col]].to_csv(path, index=False)
        client_csvs[client_id] = path
        print(f"[sim] client {client_id}: {len(frame)} rows | mix={label_mix[client_id]}")

    py = sys.executable
    eval_csv = Path(args.eval_csv)

    for round_idx in range(start_round, cfg.rounds + 1):
        bundle_paths: list[Path] = []
        round_failed_client: str | None = None
        for client_id, csv_path in client_csvs.items():
            bundle_path = BUNDLES_DIR / f"round{round_idx:02d}_{client_id}.json"
            bundle_paths.append(bundle_path)
            if not args.skip_train:
                cmd = internal_module_cmd(
                    py,
                    CLIENT_MODULE,
                    "--client-id",
                    client_id,
                    "--round",
                    str(round_idx),
                    "--csv",
                    str(csv_path),
                    "--global-adapter",
                    str(global_dir),
                    "--out-bundle",
                    str(bundle_path),
                    "--local-epochs",
                    str(cfg.local_epochs),
                    "--algorithm",
                    cfg.algorithm,
                    "--prox-mu",
                    str(cfg.prox_mu),
                    "--seed",
                    str(cfg.seed),
                    "--base-model",
                    cfg.base_model,
                    "--config-json",
                    str(config_json),
                )
                if cfg.algorithm == "scaffold":
                    c_local_path = scaffold_dir / f"{client_id}.pt"
                    cmd.extend(
                        [
                            "--scaffold-c-global",
                            str(scaffold_c_global),
                            "--scaffold-c-local",
                            str(c_local_path),
                            "--scaffold-c-out",
                            str(c_local_path),
                        ]
                    )
                if args.enable_dp:
                    cmd.extend(
                        [
                            "--enable-dp",
                            "--dp-scope",
                            args.dp_scope,
                            "--dp-noise-multiplier",
                            str(args.dp_noise_multiplier),
                            "--dp-delta",
                            str(args.dp_delta),
                        ]
                    )
                try:
                    _run(
                        cmd,
                        timeout_seconds=(
                            args.client_timeout_seconds
                            if args.client_timeout_seconds > 0
                            else None
                        ),
                    )
                except subprocess.TimeoutExpired as exc:
                    round_failed_client = client_id
                    timeout_seconds = args.client_timeout_seconds
                    _write_round_failure(
                        run_dir,
                        round_idx=round_idx,
                        client_id=client_id,
                        error=f"client subprocess timed out after {timeout_seconds} seconds",
                    )
                    raise SystemExit(
                        f"[sim] round {round_idx} FAILED at client {client_id}: "
                        f"timed out after {timeout_seconds} seconds; round not aggregated"
                    ) from exc
                except subprocess.CalledProcessError as exc:
                    round_failed_client = client_id
                    _write_round_failure(
                        run_dir,
                        round_idx=round_idx,
                        client_id=client_id,
                        error=f"client subprocess exit {exc.returncode}",
                    )
                    raise SystemExit(
                        f"[sim] round {round_idx} FAILED at client {client_id} "
                        f"(exit={exc.returncode}); round not aggregated"
                    ) from exc

        missing_bundles = [p for p in bundle_paths if not p.is_file()]
        if missing_bundles:
            _write_round_failure(
                run_dir,
                round_idx=round_idx,
                client_id=round_failed_client,
                error=f"missing bundles: {[str(p) for p in missing_bundles]}",
            )
            raise SystemExit(
                f"[sim] round {round_idx} incomplete: missing {len(missing_bundles)} client bundle(s)"
            )

        bundles = [load_bundle(p) for p in bundle_paths]
        for bundle in bundles:
            require_bundle_communication(
                bundle,
                context=f"round {round_idx} client {bundle.get('client_id')}",
            )
            dp_block = bundle.get("differential_privacy") or {}
            eps = dp_block.get("epsilon_local")
            if eps is not None:
                dp_local_epsilons.append(float(eps))
        round_exec = summarize_round_bundles(bundles, round_idx)
        comm_report_path = BUNDLES_DIR / f"round{round_idx:02d}_comm.json"

        server_cmd = internal_module_cmd(
            py,
            SERVER_MODULE,
            "--bundles",
            *[str(p) for p in bundle_paths],
            "--global-adapter",
            str(global_dir),
            "--clip-norm",
            str(cfg.clip_norm),
            "--algorithm",
            cfg.algorithm,
            "--prox-mu",
            str(cfg.prox_mu),
            "--base-model",
            cfg.base_model,
            "--config-json",
            str(config_json),
            "--comm-report",
            str(comm_report_path),
        )
        if cfg.algorithm == "scaffold":
            server_cmd.extend(["--scaffold-c-global", str(scaffold_c_global)])
        if args.aggregation_diagnostics and round_idx == 1:
            server_cmd.append("--aggregation-diagnostics")
        print("[sim]", " ".join(server_cmd))
        try:
            proc = subprocess.run(
                server_cmd,
                cwd=str(ROOT),
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as exc:
            _write_round_failure(
                run_dir,
                round_idx=round_idx,
                client_id=None,
                error=f"server subprocess exit {exc.returncode}",
            )
            raise SystemExit(
                f"[sim] round {round_idx} FAILED during server aggregation (exit={exc.returncode})"
            ) from exc
        if proc.stdout.strip():
            print(proc.stdout)

        if comm_report_path.is_file():
            comm = json.loads(comm_report_path.read_text(encoding="utf-8"))
        else:
            try:
                payload = _parse_server_summary(proc.stdout)
                comm = payload.get("communication") or {}
            except json.JSONDecodeError as exc:
                _write_round_failure(
                    run_dir,
                    round_idx=round_idx,
                    client_id=None,
                    error=f"failed to parse server communication summary: {exc}",
                )
                raise SystemExit(
                    f"[sim] round {round_idx} FAILED: missing communication report at {comm_report_path}"
                ) from exc

        if not comm:
            _write_round_failure(
                run_dir,
                round_idx=round_idx,
                client_id=None,
                error=f"missing communication report at {comm_report_path}",
            )
            raise SystemExit(
                f"[sim] round {round_idx} FAILED: communication metadata missing after server aggregation"
            )

        require_round_communication(
            comm,
            context=f"round {round_idx}",
            n_clients=len(bundles),
        )

        upload = int(comm.get("upload_bytes_total") or 0)
        download = int(comm.get("download_bytes_total") or 0)
        total_upload += upload
        total_download += download
        if comm.get("trainable_parameters") is not None:
            trainable_parameters = int(comm["trainable_parameters"])
        if comm.get("trainable_param_breakdown") is not None:
            trainable_param_breakdown = comm["trainable_param_breakdown"]
        if comm.get("adapter_bytes") is not None:
            adapter_bytes = int(comm["adapter_bytes"])

        round_record: dict = {
            "round": round_idx,
            "status": "COMPLETE",
            "n_clients": len(bundle_paths),
            "upload_bytes": upload,
            "download_bytes": download,
            "upload_mb": _mb(upload),
            "download_mb": _mb(download),
            "communication_mb": _mb(upload + download),
            "per_client_upload_bytes": comm.get("per_client_upload_bytes"),
            "per_client_download_bytes": comm.get("per_client_download_bytes"),
            "execution": round_exec,
        }
        if comm.get("aggregation_diagnostics"):
            round_record["aggregation_diagnostics"] = comm["aggregation_diagnostics"]
        if eval_each_round and not args.skip_train:
            metrics = _evaluate_global(global_dir, eval_csv, cfg)
            round_record.update(metrics)
            print(f"[sim] round {round_idx} global eval: {metrics}")
            if args.save_best_checkpoint:
                saved, best_checkpoint = maybe_save_best_checkpoint(
                    global_dir=global_dir,
                    round_idx=round_idx,
                    metrics=metrics,
                    current_best=best_checkpoint,
                )
                if saved:
                    print(
                        f"[sim] new best val checkpoint at round {round_idx} "
                        f"acc={metrics.get('accuracy')} -> {best_checkpoint.get('best_adapter_path')}"
                    )
                round_record["is_best_so_far"] = bool(saved)
        history.append(round_record)
        _clear_round_failure(run_dir)

        write_round_checkpoint(
            round_ckpt_path,
            last_completed_round=round_idx,
            config_hash=cfg_hash,
            history=history,
            total_upload=total_upload,
            total_download=total_download,
            trainable_parameters=trainable_parameters,
            trainable_param_breakdown=trainable_param_breakdown,
            adapter_bytes=adapter_bytes,
            global_adapter=str(global_dir),
            start_time=start_time_iso,
            best_checkpoint=best_checkpoint,
        )

    final_metrics = {}
    best_test_metrics = {}
    if not args.skip_train:
        final_metrics = _evaluate_global(global_dir, Path(cfg.test_csv), cfg)
        if args.save_best_checkpoint:
            best_path = Path((best_checkpoint or {}).get("best_adapter_path") or best_adapter_dir(global_dir))
            if (best_path / "adapter_config.json").is_file():
                best_test_metrics = _evaluate_global(best_path, Path(cfg.test_csv), cfg)
                print(f"[sim] best checkpoint test metrics (round {(best_checkpoint or {}).get('best_round')}): {best_test_metrics}")
            elif history:
                picked = pick_best_history_round(history)
                if picked is not None:
                    best_checkpoint = {
                        "best_round": int(picked.get("round") or 0),
                        "best_val_metrics": {
                            k: picked.get(k)
                            for k in (
                                "accuracy",
                                "macro_f1",
                                "quadratic_weighted_kappa",
                                "within_one_level_accuracy",
                                "severe_error_rate",
                                "ece",
                                "n_eval",
                            )
                            if picked.get(k) is not None
                        },
                        "best_adapter_path": str(best_adapter_dir(global_dir)),
                        "note": "best_adapter_path missing on disk; val metrics recovered from history only",
                    }

    elapsed = time.time() - t0
    run_id = os.environ.get("EDUGUARD_RUN_ID", "standalone")
    experiment_id = os.environ.get("EDUGUARD_EXPERIMENT_ID", tag)
    client_sizes = {cid: int(len(frame)) for cid, frame in parts.items()}
    comm_totals = accumulate_communication(history)
    centralized_steps = _load_centralized_optimizer_steps()
    comm_block = {
        "trainable_parameters": trainable_parameters,
        "trainable_param_breakdown": trainable_param_breakdown,
        "adapter_bytes": adapter_bytes,
        "adapter_size_mb": _mb(adapter_bytes or 0),
        "total_upload_bytes": comm_totals["total_upload_bytes"],
        "total_download_bytes": comm_totals["total_download_bytes"],
        "per_round_upload_bytes": comm_totals["per_round_upload_bytes"],
        "per_round_download_bytes": comm_totals["per_round_download_bytes"],
        "per_client_upload_bytes_last_round": (
            history[-1].get("per_client_upload_bytes") if history else None
        ),
        "per_client_download_bytes_last_round": (
            history[-1].get("per_client_download_bytes") if history else None
        ),
    }
    if not args.skip_train:
        require_result_communication(
            comm_block,
            configured_rounds=int(cfg.rounds),
            completed_rounds=len(history),
        )
    report = build_federated_result_report(
        cfg=cfg,
        run_id=run_id,
        experiment_id=experiment_id,
        git_revision=git_revision(),
        config_hash=cfg_hash,
        dataset_hashes=dataset_hashes(),
        client_sample_counts=client_sizes,
        partition_strategy=cfg.partition,
        dirichlet_alpha=float(cfg.dirichlet_alpha) if cfg.partition == "non_iid_label" else None,
        setting_tag=tag,
        global_adapter=str(global_dir),
        results_json_path=str(results_path),
        round_checkpoint_path=str(round_ckpt_path),
        communication=comm_block,
        final_test_metrics=final_metrics if final_metrics else None,
        runtime_seconds=elapsed,
        start_time=start_time_iso,
        history=history,
        status="EXECUTED" if not args.skip_train else "STRUCTURE_ONLY",
        centralized_optimizer_steps=centralized_steps,
    )
    # Backward-compatible aliases used by utility_gap_report / parity scripts
    report["final_test_metrics"] = final_metrics
    report["client_sizes"] = client_sizes
    report["client_label_distribution"] = label_mix
    report["simulation"] = "eduguard_federated_qwen25_0.5b_bloom_lora"
    report["simulation_note"] = (
        "Simulated federated learning on partitioned Figshare Bloom labels. "
        "Not multi-institution deployment."
    )
    report["label_mode"] = args.label_mode
    if best_checkpoint:
        report["best_checkpoint"] = best_checkpoint
        report["best_test_metrics"] = best_test_metrics or None
    report["privacy_disclaimer"] = (
        "Client-side Opacus DP-SGD was applied per locked Phase-2A procedure. "
        "Server aggregation does not add Gaussian noise. Federated epsilon uses a "
        "conservative naive composition bound unless a dedicated FL accountant is added."
        if args.enable_dp
        else (
            "Federated training keeps raw client data local during collaborative "
            "optimization but does not by itself provide formal protection against "
            "inference attacks on updates, secure aggregation, or differential privacy."
        )
    )
    if args.enable_dp:
        report["differential_privacy"] = compose_federated_privacy_report(
            client_epsilons=dp_local_epsilons,
            rounds=int(cfg.rounds),
            delta=float(args.dp_delta),
            noise_multiplier=float(args.dp_noise_multiplier),
            dp_mode=normalize_dp_mode((dp_lock or {}).get("dp_mode")),
        )
        report["differential_privacy"]["lock_path"] = str(dp_lock_path) if dp_lock_path else None
        report["differential_privacy"]["enabled"] = True
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[sim] done -> {global_dir}")
    print(f"[sim] report -> {results_path}")
    print(
        json.dumps(
            {
                "final_test_metrics": final_metrics,
                "best_checkpoint": best_checkpoint,
                "best_test_metrics": best_test_metrics or None,
                "communication": report["communication"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
