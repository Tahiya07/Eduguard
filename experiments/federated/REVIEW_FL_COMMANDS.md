# Review FL commands (simulated only)

All commands assume repo root:

```powershell
cd C:\Users\tahiy\PycharmProjects\Eduguard
```

Use the same Python env that has the federated deps:

```powershell
pip install -r requirements-federated.txt
```

Metrics written by the simulator: **accuracy, macro-F1, QWK, ECE** (plus within-1 / severe error).

---

## 0) Sanity smoke (SCAFFOLD + FedAvg, 1 round)

```powershell
python experiments/federated/scripts/run_review_fl_sweep.py --profile smoke --dry-run
python experiments/federated/scripts/run_review_fl_sweep.py --profile smoke
```

---

## Checkpoint / resume after shutdown

Resume is **on by default**. Re-run the same sweep command after a crash or PC shutdown:

- Finished jobs (results JSON with metrics) are **skipped**.
- Unfinished jobs continue from `artifacts/federated/runs/<tag>/round_checkpoint.json` (simulation mid-round resume).
- A failed job is **retried in place** (same tag, keeps checkpoint); after retries the sweep **stops** (`--fail-fast`) so the next experiment does not start from round 1.
- The sweep manifest is rewritten after **every** job: `artifacts/federated/results/review_fl_sweep_manifest.json`.

Force a clean restart of jobs (discard round checkpoints):

```powershell
python experiments/federated/scripts/run_review_fl_sweep.py --profile core --seeds 42,43,44,45,46 --rounds 20 --fresh --no-resume
```

---

## 1) Review-minimum core grid (recommended first real run)

3 algorithms × (IID + Dirichlet α∈{0.1,0.3,0.5,1.0}) × 5 seeds × 20 rounds, 8 clients:

```powershell
python experiments/federated/scripts/run_review_fl_sweep.py --profile core --seeds 42,43,44,45,46 --rounds 20
```

Dry-run first:

```powershell
python experiments/federated/scripts/run_review_fl_sweep.py --profile core --dry-run
```

One algorithm only:

```powershell
python experiments/federated/scripts/run_review_fl_sweep.py --profile core --only-algorithm scaffold
python experiments/federated/scripts/run_review_fl_sweep.py --profile core --only-algorithm fedprox
python experiments/federated/scripts/run_review_fl_sweep.py --profile core --only-algorithm fedavg
```

---

## 2) One-factor sweeps (clients / alpha / local-n / algo)

```powershell
python experiments/federated/scripts/run_review_fl_sweep.py --profile one_factor --seeds 42,43,44,45,46 --rounds 20
```

---

## 3) Rounds 20 vs 50 (non-IID α=0.5)

```powershell
python experiments/federated/scripts/run_review_fl_sweep.py --profile rounds --seeds 42,43,44,45,46
```

---

## 4) Single manual simulation examples

FedProx IID 20 rounds (paper-style). Omit `--fresh` to resume mid-run; add it only for a clean restart:

```powershell
python -m training.federated.simulation --clients 8 --rounds 20 --local-epochs 3 --algorithm fedprox --prox-mu 0.01 --partition iid --seed 42 --experiment-tag review_manual_fedprox_iid_c8_r20_s42 --save-best-checkpoint --resume
```

FedAvg non-IID α=0.1:

```powershell
python -m training.federated.simulation --clients 8 --rounds 20 --algorithm fedavg --partition non_iid_label --alpha 0.1 --seed 42 --experiment-tag review_manual_fedavg_noniid_a0.1_c8_r20_s42 --save-best-checkpoint --resume
```

SCAFFOLD non-IID α=0.5, 8 clients, capped 100 samples/client:

```powershell
python -m training.federated.simulation --clients 8 --rounds 20 --algorithm scaffold --partition non_iid_label --alpha 0.5 --seed 42 --max-samples-per-client 100 --experiment-tag review_manual_scaffold_noniid_a0.5_c8_r20_s42_n100 --save-best-checkpoint --resume
```

Client-count example (20 clients):

```powershell
python -m training.federated.simulation --clients 20 --rounds 20 --algorithm fedprox --partition iid --seed 42 --experiment-tag review_manual_fedprox_iid_c20_r20_s42 --save-best-checkpoint --resume
```

---

## 5) Summarize multi-seed results

```powershell
python experiments/federated/scripts/summarize_review_fl.py
```

Outputs:

- `artifacts/federated/results/review_fl_summary.csv`
- `artifacts/federated/results/review_fl_summary.md`
- sweep manifest: `artifacts/federated/results/review_fl_sweep_manifest.json`

---

## Notes for the paper

- Every run is **simulated** on Figshare Bloom partitions (`label_mode=ground_truth`).
- Do **not** describe these as multi-university deployments.
- Legacy matrix (FedAvg/FedProx × IID/non-IID α=0.5 only) remains:

```powershell
python experiments/federated/scripts/run_fl_matrix.py --clients 8 --rounds 5
```
