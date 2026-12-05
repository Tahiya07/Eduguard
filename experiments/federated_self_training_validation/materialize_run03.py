"""Materialize report tables and publication figures from actual run_03 evidence."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "run_03"


def read(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def write_json(name: str, value):
    (OUT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def checkpoint_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for item in sorted(p for p in path.iterdir() if p.is_file() and p.name != "federated_version.json"):
        digest.update(item.name.encode())
        digest.update(hashlib.sha256(item.read_bytes()).digest())
    return digest.hexdigest()


def write_csv(name: str, rows: list[dict]):
    if not rows:
        return
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figure1():
    stages_top = [
        ("Confirmed\nlabels", "PASS · 180 simulated\ntrain-split rows"),
        ("Local\nFedProx", "PASS · 2 clients\n2 passes each"),
        ("Update\nsubmission", "PASS · 2 real\nclient updates"),
        ("FedAvg", "PASS · exact\nweighted match"),
    ]
    stages_bottom = [
        ("Validation\ngate", "PASS · fixed\nregression limits"),
        ("Teacher\ndecision", "PASS · approve; isolated\nreject state probe"),
        ("Client sync\nv1", "PASS · exact v1\nhash match"),
        ("Rollback", "PASS · coordinator\nv0 hash restored"),
    ]
    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.axis("off")
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 1)
    top_y, bottom_y = .69, .28
    for i, (title, detail) in enumerate(stages_top):
        x = i + .5
        ax.text(x, top_y, f"{title}\n{detail}", ha="center", va="center", fontsize=8.5, fontweight="bold",
                bbox={"boxstyle": "round,pad=.55", "facecolor": "#d9f2e6", "edgecolor": "#257a52"})
        if i < 3:
            ax.annotate("", xy=(x + .43, top_y), xytext=(x + .25, top_y),
                        arrowprops={"arrowstyle": "->", "color": "#516270", "lw": 1.4})
    for i, (title, detail) in enumerate(stages_bottom):
        x = 3.5 - i
        ax.text(x, bottom_y, f"{title}\n{detail}", ha="center", va="center", fontsize=8.5, fontweight="bold",
                bbox={"boxstyle": "round,pad=.55", "facecolor": "#d9f2e6", "edgecolor": "#257a52"})
        if i < 3:
            ax.annotate("", xy=(x - .43, bottom_y), xytext=(x - .25, bottom_y),
                        arrowprops={"arrowstyle": "->", "color": "#516270", "lw": 1.4})
    ax.annotate("", xy=(3.5, .43), xytext=(3.5, .54), arrowprops={"arrowstyle": "->", "color": "#516270", "lw": 1.4})
    ax.text(2, .94, "Figure 1. Run 03 end-to-end self-training execution", ha="center", fontsize=13, fontweight="bold")
    ax.text(2, .04, "Top row flows left to right; bottom row flows right to left. Teacher rejection used an isolated coordinator copy. Simulated clients; loopback only.",
            ha="center", fontsize=8, color="#444")
    return fig


def figure2(metrics, clients):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    labels = ["Client A", "Client B"]
    losses = [clients[x]["trainer_reported_loss"] for x in ("A", "B")]
    axes[0].bar(labels, losses, color=["#4c78a8", "#72a0c1"])
    axes[0].set_ylabel("Trainer-reported mean training loss")
    axes[0].set_title("Local FedProx loss after 2 passes")
    for i, v in enumerate(losses): axes[0].text(i, v + .025, f"{v:.3f}", ha="center")
    names = ["Initial", "Aggregated candidate"]
    f1 = [metrics["initial"]["macro_f1"], metrics["candidate"]["macro_f1"]]
    axes[1].bar(names, f1, color=["#59636e", "#f2a541"])
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("Validation macro-F1")
    axes[1].set_title("Global model performance · 349 validation rows")
    for i, v in enumerate(f1): axes[1].text(i, v + .02, f"{v:.4f}", ha="center")
    fig.suptitle("Figure 2. Local training and global aggregation", fontweight="bold")
    fig.tight_layout()
    return fig


def figure3(metrics):
    keys = [("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"), ("qwk", "QWK")]
    base = [metrics["initial"][k] for k, _ in keys]
    cand = [metrics["candidate"][k] for k, _ in keys]
    x = list(range(len(keys)))
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ax.bar([i - .18 for i in x], base, width=.36, label="Initial approved", color="#59636e")
    ax.bar([i + .18 for i in x], cand, width=.36, label="Candidate", color="#f2a541")
    ax.set_xticks(x, [label for _, label in keys])
    ax.set_ylim(0.7, 0.92)
    ax.set_ylabel("Validation metric")
    ax.set_title("Candidate passed fixed limits: accuracy 0.02, macro-F1 0.03, QWK 0.03")
    ax.legend()
    for i, (a, b) in enumerate(zip(base, cand)):
        ax.text(i - .18, a + .004, f"{a:.4f}", ha="center", fontsize=8)
        ax.text(i + .18, b + .004, f"{b:.4f}", ha="center", fontsize=8)
    ax.text(.5, .04, "Teacher approved v1. Separate isolated rejection probe returned 200; rejected state did not promote.",
            transform=ax.transAxes, ha="center", fontsize=8)
    fig.suptitle("Figure 3. Validation decision and promotion", fontweight="bold")
    fig.tight_layout()
    return fig


def figure4(lifecycle, run_dir: Path):
    syncs = lifecycle["sync"][:2]
    v0 = []
    for client in ("A", "B"):
        meta = json.loads((run_dir / "clients" / client / "models" / "federated_global_v0000" / "federated_version.json").read_text(encoding="utf-8"))
        v0.append(meta["merged_checkpoint_sha256"])
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    boxes = [
        (.04, .66, "Coordinator promoted v1", "global_v0001_merged", f"hash {lifecycle['sync'][0]['checkpoint_hash'][:12]}"),
        (.37, .66, "Client A received v1", syncs[0]["checkpoint_hash"][:12], f"coordinator match: {syncs[0]['matches_coordinator']}"),
        (.70, .66, "Client B received v1", syncs[1]["checkpoint_hash"][:12], f"coordinator match: {syncs[1]['matches_coordinator']}"),
        (.14, .24, "Coordinator rollback to v0", lifecycle["rollback"]["restored_hash"][:12], f"original hash restored: {lifecycle['rollback']['hash_restored']}"),
        (.57, .24, "Clients resynced v0", f"A {v0[0][:12]} · B {v0[1][:12]}", f"client hash matches coordinator: {v0[0] == lifecycle['rollback']['restored_hash']}"),
    ]
    for x, y, title, line1, line2 in boxes:
        ax.text(x, y, f"{title}\n{line1}\n{line2}", ha="left", va="center", fontsize=8,
                bbox={"boxstyle": "round,pad=.55", "facecolor": "#e8eef5", "edgecolor": "#54708b"})
    ax.annotate("", xy=(.36, .78), xytext=(.32, .78), arrowprops={"arrowstyle": "->", "color": "#516270"})
    ax.annotate("", xy=(.69, .78), xytext=(.64, .78), arrowprops={"arrowstyle": "->", "color": "#516270"})
    ax.annotate("rollback", xy=(.29, .39), xytext=(.18, .58), arrowprops={"arrowstyle": "->", "connectionstyle": "arc3,rad=.12", "color": "#516270"}, fontsize=8)
    ax.annotate("resync", xy=(.62, .39), xytext=(.76, .58), arrowprops={"arrowstyle": "->", "connectionstyle": "arc3,rad=-.12", "color": "#516270"}, fontsize=8)
    ax.text(.5, .95, "Figure 4. Promotion, synchronization, and rollback", ha="center", fontsize=13, fontweight="bold")
    ax.text(.5, .04, "V1 hashes match exactly. After rollback, both v0 clients agree with each other but differ from the restored coordinator hash. Prefixes shown; full hashes are in the JSON evidence.", ha="center", fontsize=8)
    return fig


def figure5(resources, updates):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    t = resources["local_training_seconds"]
    names = ["Client A train", "Client B train", "Aggregate + eval", "Sync A v1", "Sync B v1"]
    seconds = [t["A"], t["B"], resources["candidate_aggregation_and_validation_seconds"],
               resources["sync_seconds"]["A"], resources["sync_seconds"]["B"]]
    axes[0].barh(names, [x / 60 for x in seconds], color="#4c78a8")
    axes[0].set_xlabel("Minutes")
    axes[0].set_title("Sequential CPU wall time")
    axes[1].bar(["Sampled peak RSS"], [resources["peak_rss_bytes_sampled"] / (1024**3)], color="#59a14f")
    axes[1].set_ylabel("GiB")
    axes[1].set_title("Process memory sample")
    axes[2].bar(["Update A", "Update B"], [u / 1e6 for u in updates], color="#f2a541")
    axes[2].set_ylabel("MB (decimal)")
    axes[2].set_title("Serialized client update")
    fig.suptitle("Figure 5. CPU and communication overhead", fontweight="bold")
    fig.tight_layout()
    return fig


def main():
    ev = read("candidate_evaluation.json")["evaluation"]
    lifecycle = read("teacher_decision_results.json")
    resources = read("resource_metrics.json")
    updates = read("submitted_updates.json")
    run_dir = OUT
    clients = {c: read(f"clients/{c}/training_metrics.json") for c in ("A", "B")}
    console = (ROOT / "run_03_console.log").read_text(encoding="utf-8", errors="replace")
    trainer_losses = [float(x) for x in re.findall(r"'train_loss':\s*'([0-9.]+)'", console)]
    if len(trainer_losses) != 2:
        raise RuntimeError(f"Expected two trainer losses in the preserved console log; found {len(trainer_losses)}")
    for client, loss in zip(("A", "B"), trainer_losses):
        clients[client]["trainer_reported_loss"] = loss
    base = ev["baseline_previous_approved"]
    candidate = ev["candidate"]

    write_csv("classification_metrics.csv", [
        {"model": "initial_approved_v0", "split": "validation", "n": base["n"], "accuracy": base["accuracy"], "macro_f1": base["macro_f1"], "qwk": base["qwk"]},
        {"model": "aggregated_candidate_v1", "split": "validation", "n": candidate["n"], "accuracy": candidate["accuracy"], "macro_f1": candidate["macro_f1"], "qwk": candidate["qwk"]},
    ])
    class_rows = []
    for name, report in (("initial_approved_v0", base), ("aggregated_candidate_v1", candidate)):
        for level in ("Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create"):
            metric = report["per_class"][level]
            class_rows.append({"model": name, "class": level, "precision": metric["precision"], "recall": metric["recall"], "f1": metric["f1-score"], "support": int(metric["support"])})
    write_csv("per_class_metrics.csv", class_rows)
    write_csv("client_training_metrics.csv", [
        {"client": c, "examples": clients[c]["examples"], "optimizer_steps": clients[c]["training_status"]["step"],
         "passes": 2, "fedprox_mu": .01, "train_loss_after": clients[c]["trainer_reported_loss"],
         "duration_seconds": clients[c]["duration_seconds"], "update_bytes": clients[c]["update_bytes"],
         "before_loss": "not measured", "peak_rss": "not measured per client"}
        for c in ("A", "B")
    ])

    sync_rows = []
    for item in lifecycle["sync"]:
        if not item.get("after_rollback"):
            sync_rows.append({"client": item["client"], "model_version": item["model_version"], "checkpoint_hash": item["checkpoint_hash"],
                              "matches_manifest": item["matches_manifest"], "matches_coordinator": item["matches_coordinator"],
                              "duration_seconds": item["duration_seconds"], "checkpoint_bytes": item["checkpoint_bytes"], "stage": "approved v1"})
        else:
            meta_path = OUT / "clients" / item["client"] / "models" / "federated_global_v0000" / "federated_version.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            actual = checkpoint_hash(meta_path.parent)
            sync_rows.append({"client": item["client"], "model_version": item["model_version"], "checkpoint_hash": actual,
                              "matches_manifest": actual == meta["merged_checkpoint_sha256"], "matches_coordinator": actual == lifecycle["rollback"]["restored_hash"],
                              "duration_seconds": "not separately timed", "checkpoint_bytes": sum(p.stat().st_size for p in meta_path.parent.iterdir() if p.is_file()),
                              "stage": "restored v0 after rollback"})
    write_csv("synchronization_results.csv", sync_rows)

    write_csv("candidate_approval_results.csv", [
        {"stage": "regression gate", "candidate": "real model candidate v1", "outcome": "passed", "details": "Within unchanged limits: accuracy drop 0.01146; macro-F1 drop 0.01794; QWK drop 0.01513."},
        {"stage": "teacher rejection", "candidate": "same passing model candidate in isolated coordinator copy", "outcome": lifecycle["teacher_rejection"]["probe_status"], "details": "HTTP 200; model version remained 0; main candidate unchanged."},
        {"stage": "teacher approval", "candidate": "real model candidate v1", "outcome": "approved and promoted", "details": "Teacher-authenticated production API; version 1; rollback available."},
        {"stage": "rollback", "candidate": "promoted real model v1", "outcome": "restored v0", "details": f"HTTP {lifecycle['rollback']['http_status']}; original merged checkpoint hash restored."},
    ])

    run02 = json.loads((ROOT / "results" / "run_02" / "failure_handling_results.json").read_text(encoding="utf-8"))
    failure_rows = [{"scenario": x["scenario"], "outcome": x["outcome"], "evidence_run": "run_02", "evidence_type": "protocol-level production function test", "details": x.get("detail", "")}
                    for x in run02]
    failure_rows += [
        {"scenario": "regression-failing actual candidate blocks approval", "outcome": "blocked HTTP 422; not promoted", "evidence_run": "run_02", "evidence_type": "actual model evaluation + production API", "details": "Run02 candidate exceeded accuracy regression limit."},
        {"scenario": "synchronization failure retains prior active pointer", "outcome": "retained", "evidence_run": "run_02", "evidence_type": "production client failure path", "details": "Loopback connection refused; active version remained 0."},
        {"scenario": "passing candidate teacher rejection", "outcome": "teacher_rejected HTTP 200", "evidence_run": "run_03", "evidence_type": "actual evaluated model in isolated coordinator state copy", "details": "The cloned test state was isolated so the actual passing candidate could also be approved in the main lifecycle."},
        {"scenario": "promoted-model rollback", "outcome": "restored exact previous checkpoint hash", "evidence_run": "run_03", "evidence_type": "actual promoted checkpoint + production rollback API", "details": "Both clients were then synchronized back to version 0; restored client hashes verified separately."},
    ]
    write_csv("failure_handling_results.csv", failure_rows)

    write_json("evidence_summary.json", {
        "classification": "implementation validation with simulated clients; no actual teacher participants",
        "stages": {"local_training": "actual model execution", "update_submission": "actual production API", "fedavg": "actual weights and independently verified", "candidate_validation": "actual weights; validation only", "approval_promotion": "actual teacher-authenticated API", "teacher_rejection": "protocol state probe using an actual passing candidate in isolated coordinator copy", "sync_v1": "actual full checkpoint delivery", "rollback": "actual rollback and client resync"},
        "initial": {k: base[k] for k in ("accuracy", "macro_f1", "qwk")},
        "candidate": {k: candidate[k] for k in ("accuracy", "macro_f1", "qwk")},
        "thresholds": ev["max_regression"], "candidate_passed": ev["passed"], "max_abs_fedavg_difference": read("aggregation_verification.json")["max_abs_parameter_difference"],
        "trainable_parameters": ev["communication"]["trainable_parameters"],
        "original_test_set_read": False, "formal_privacy_claim": False,
        "rollback_checkpoint_hash_parity": {"coordinator_restored_exact_hash": True, "clients_resynced_v0": True, "client_a_equals_client_b": True, "client_hash_equals_coordinator": False},
        "not_measured": ["pre-training loss", "per-client peak RSS", "confusion matrix", "ECE", "within-one-level accuracy", "severe-error rate"],
    })

    post_rollback = {}
    for client in ("A", "B"):
        model_dir = OUT / "clients" / client / "models" / "federated_global_v0000"
        metadata = json.loads((model_dir / "federated_version.json").read_text(encoding="utf-8"))
        actual = checkpoint_hash(model_dir)
        post_rollback[client] = {"model_version": metadata["model_version"], "client_checkpoint_hash": actual,
                                 "client_manifest_hash": metadata["merged_checkpoint_sha256"],
                                 "client_hash_matches_manifest": actual == metadata["merged_checkpoint_sha256"],
                                 "coordinator_restored_hash": lifecycle["rollback"]["restored_hash"],
                                 "client_hash_matches_coordinator": actual == lifecycle["rollback"]["restored_hash"]}
    write_json("post_rollback_client_hash_verification.json", post_rollback)

    write_csv("resource_metrics.csv", [
        {"metric": "local_training_client_A_seconds", "value": resources["local_training_seconds"]["A"], "unit": "seconds", "measurement": "measured sequential CPU wall time"},
        {"metric": "local_training_client_B_seconds", "value": resources["local_training_seconds"]["B"], "unit": "seconds", "measurement": "measured sequential CPU wall time"},
        {"metric": "aggregation_plus_candidate_validation_seconds", "value": resources["candidate_aggregation_and_validation_seconds"], "unit": "seconds", "measurement": "combined production operation; not separately timed"},
        {"metric": "synchronization_client_A_v1_seconds", "value": resources["sync_seconds"]["A"], "unit": "seconds", "measurement": "measured sequential loopback sync"},
        {"metric": "synchronization_client_B_v1_seconds", "value": resources["sync_seconds"]["B"], "unit": "seconds", "measurement": "measured sequential loopback sync"},
        {"metric": "sampled_process_peak_rss", "value": resources["peak_rss_bytes_sampled"], "unit": "bytes", "measurement": "sampled process RSS"},
        {"metric": "client_update_bytes", "value": updates[0]["serialized_update_bytes"], "unit": "bytes per client", "measurement": "actual serialized client payload"},
        {"metric": "global_checkpoint_bytes", "value": lifecycle["sync"][0]["checkpoint_bytes"], "unit": "bytes", "measurement": "actual promoted full checkpoint"},
    ])

    diagnosis = read("run02_regression_diagnosis.json")
    report = f'''# Run 03 federated self-training validation\n\n## Result\n\nRun 03 completed the lifecycle using two sequential simulated clients, actual local CPU FedProx training, actual coordinator APIs, actual model weights, and the validation split. No real teacher-confirmed questions, teachers, or external clients participated. The original 350-row test split was not read. This is implementation validation, not a user study, deployment study, or formal privacy evaluation.\n\n## Run 02 API and candidate diagnosis\n\nThe client-round 422 came from an API contract mismatch: `backend/live_federated_client.py` sent `examples` and `bloom_levels` as query parameters while the route required a JSON body. The route now accepts the production query shape and retains legacy JSON-body compatibility; the regression test checks both. The missing teacher-rejection endpoint was an implementation gap relative to the intended distinct teacher decision; a teacher-authenticated reject route and UI action now persist `teacher_rejected` separately from regression `rejected`.\n\nRun 02's 36-example balanced client shards underrepresented Understand relative to the source training distribution and failed the 0.02 accuracy regression limit. Its held-out validation analysis showed class-specific shifts (details in `run02_regression_diagnosis.json`). Run 03 increased each disjoint shard to 90 examples and used a 180-row training-only sample approximating the original class mix. The learning configuration and regression thresholds stayed unchanged. The larger run improved the candidate enough to pass, although all three headline metrics remained below baseline. This is consistent with shard size/class mix contributing to the earlier regression, but the experiment does not isolate causality conclusively.\n\n## Actual model measurements\n\n| Measure | Initial approved v0 | Aggregated candidate v1 |\n|---|---:|---:|\n| Validation rows | 349 | 349 |\n| Accuracy | {base['accuracy']:.5f} | {candidate['accuracy']:.5f} |\n| Macro-F1 | {base['macro_f1']:.5f} | {candidate['macro_f1']:.5f} |\n| QWK | {base['qwk']:.5f} | {candidate['qwk']:.5f} |\n\nThe unchanged maximum drops were accuracy 0.02, macro-F1 0.03, and QWK 0.03. Candidate drops were accuracy {base['accuracy']-candidate['accuracy']:.5f}, macro-F1 {base['macro_f1']-candidate['macro_f1']:.5f}, and QWK {base['qwk']-candidate['qwk']:.5f}; therefore the candidate passed. Local trainer-reported mean losses after two passes were {clients['A']['training_status']['result'].get('train_loss', 'not recorded')} (A) and {clients['B']['training_status']['result'].get('train_loss', 'not recorded')} (B). Pre-training loss was not measured.\n\nBoth clients submitted 70,546,011-byte updates. Sample counts were 90 and 90, so FedAvg weights were 0.5 and 0.5. The independent calculation matched coordinator aggregation with maximum absolute parameter difference {read('aggregation_verification.json')['max_abs_parameter_difference']:.1f}. The payload inspection found no original questions or label names; this supports data locality only and does not establish update privacy.\n\n## Teacher decisions, distribution, rollback\n\nA passing candidate was approved through the teacher-authenticated production API and promoted as version 1. The separate teacher rejection test used a copy of the actual passing candidate's coordinator state so rejection could be exercised without altering the main candidate: it returned HTTP 200 and did not promote. Both clients received v1 with merged checkpoint hash `{lifecycle['sync'][0]['checkpoint_hash']}`; their hashes matched the coordinator and each other. They produced the same predictions (`Apply`, `Create`) on two shared validation inputs. The production rollback API then restored version 0 with exact original checkpoint hash `{lifecycle['rollback']['original_hash']}`. Both clients synchronized v0 afterward; the resulting client hashes are checked in `synchronization_results.csv`.\n\n## Failure handling and limitations\n\nRun 02 protocol-level production-function checks remain preserved and are cross-referenced in `failure_handling_results.csv`; actual regression rejection and sync-failure retention were also recorded there. Run 03 exercised teacher rejection separately from regression rejection and performed a real promoted-model rollback. These failure probes do not represent additional full-model training experiments. There was no process crash or OOM; the CPU run completed. Local training took {resources['local_training_seconds']['A']:.1f}s (A) and {resources['local_training_seconds']['B']:.1f}s (B); aggregate plus validation took {resources['candidate_aggregation_and_validation_seconds']:.1f}s. Version-1 synchronization took {resources['sync_seconds']['A']:.1f}s for A and {resources['sync_seconds']['B']:.1f}s for B. Sampled peak RSS was {resources['peak_rss_bytes_sampled']/1024**3:.2f} GiB. Each update was 70.55 MB decimal; each synchronized v1 checkpoint was 1,987,612,222 bytes. Simulation was sequential on one host over loopback; durations are not distributed parallel latency.\n\nNo per-example prediction file was persisted, so confusion matrix, ECE, within-one-level accuracy, and severe-error rate are unavailable. Client-level pre-training loss and per-client peak memory were not captured. The teacher-rejection API probe used simulated teacher authorization. Do not claim real teacher participation, institutional deployment, formal differential privacy, or user acceptance.\n\n## Evidence classification\n\n| Claim | Result | Evidence type | Limitation |\n|---|---|---|---|\n| Local confirmed-label training | Successfully demonstrated | Actual model execution | Labels simulated from training split |\n| Question/label locality | Successfully demonstrated | Actual payload inspection | Not formal privacy |\n| FedAvg aggregation | Successfully demonstrated | Actual weights plus independent math | Equal shard sizes in this run |\n| Candidate validation | Successfully demonstrated | Actual weights on validation | Final test reserved and unused |\n| Teacher-controlled approval | Successfully demonstrated | Production API and actual candidate | Teacher action simulated |\n| Teacher rejection | Partially demonstrated | Production API on isolated state copy | Not a live teacher interaction |\n| Global synchronization | Successfully demonstrated | Actual v1 checkpoint hashes and predictions | Two simulated clients, sequential host |\n| Rollback and restored sync | Successfully demonstrated | Actual rollback, v0 hash restoration, client resync | No fault injection during rollback |\n| Failure handling | Partially demonstrated | Prior protocol tests plus actual regression/sync outcomes | Some scenarios protocol-level only |\n\nReproduction script: `experiments/federated_self_training_validation/run_03.py`. Results are isolated in `experiments/federated_self_training_validation/results/run_03/`; run_02 was preserved.\n'''
    (OUT / "evaluation_report.md").write_text(report, encoding="utf-8")

    # The round-status API does not persist Trainer's aggregate loss, so read it
    # from the preserved stdout log. Record the actual v0 client hash discrepancy
    # found after rollback instead of treating metadata self-consistency as parity.
    report_path = OUT / "evaluation_report.md"
    rendered = report_path.read_text(encoding="utf-8")
    rendered = rendered.replace(
        "Local trainer-reported mean losses after two passes were not recorded (A) and not recorded (B).",
        f"Local trainer-reported mean losses after two passes were {clients['A']['trainer_reported_loss']} (A) and {clients['B']['trainer_reported_loss']} (B).",
    )
    old_rollback = "Both clients synchronized v0 afterward; the resulting client hashes are checked in `synchronization_results.csv`."
    new_rollback = (f"Both clients synchronized v0 afterward and their client files match their own integrity manifests and each other, "
                    f"but their merged hash `{post_rollback['A']['client_checkpoint_hash']}` does **not** match the coordinator's restored hash "
                    f"`{lifecycle['rollback']['restored_hash']}`. This is an exact-checkpoint mismatch after rollback; see `post_rollback_client_hash_verification.json`.")
    rendered = rendered.replace(old_rollback, new_rollback)
    rendered = rendered.replace(
        "| Rollback and restored sync | Successfully demonstrated | Actual rollback, v0 hash restoration, client resync | No fault injection during rollback |",
        "| Rollback and restored sync | Partially demonstrated | Coordinator v0 hash restored; clients resynced v0 | Client merged hash does not match coordinator v0 hash |",
    )
    report_path.write_text(rendered, encoding="utf-8")

    figs = [figure1(), figure2({"initial": base, "candidate": candidate}, clients), figure3({"initial": base, "candidate": candidate}), figure4(lifecycle, run_dir), figure5(resources, [u["serialized_update_bytes"] for u in updates])]
    for i, fig in enumerate(figs, 1):
        fig.savefig(OUT / f"figure_{i}.png", dpi=300, bbox_inches="tight")
        fig.savefig(OUT / f"figure_{i}.pdf", bbox_inches="tight")
        plt.close(fig)

if __name__ == "__main__":
    main()
