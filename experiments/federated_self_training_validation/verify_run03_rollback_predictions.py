"""Compare coordinator and both client v0 predictions on shared validation inputs."""
from __future__ import annotations

import gc
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
sys.path.insert(0, str(REPO))
from predict_bloom import QwenBloomPredictor

OUT = ROOT / "results" / "run_03"
BASE = REPO / "models" / "qwen_bloom_federated0.5B_fedprox_iid_r20_best_r20_merged"
VAL = REPO / "data" / "figshare_bloom_v1_val.csv"


def main():
    torch.set_num_threads(4)
    frame = pd.read_csv(VAL).dropna(subset=["question"])
    questions = [str(frame.iloc[i]["question"]) for i in (0, 1)]
    model_dirs = {
        "coordinator_restored_v0": BASE,
        "client_A_resynced_v0": OUT / "clients" / "A" / "models" / "federated_global_v0000",
        "client_B_resynced_v0": OUT / "clients" / "B" / "models" / "federated_global_v0000",
    }
    predictions = {}
    for label, directory in model_dirs.items():
        predictor = QwenBloomPredictor(model_dir=str(directory), model_size="0.5b")
        predictions[label] = [predictor.predict(q)["prediction"] for q in questions]
        del predictor
        gc.collect()
    result = {
        "split": "validation",
        "inputs": 2,
        "test_split_read": False,
        "predictions": predictions,
        "all_predictions_equal": len({tuple(v) for v in predictions.values()}) == 1,
        "interpretation": "Prediction parity does not replace the observed file-hash mismatch; it only checks these two inputs.",
    }
    (OUT / "post_rollback_prediction_consistency.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
