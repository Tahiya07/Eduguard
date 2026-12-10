"""Fine-tune models/bge-small as a refuse/answer classifier on the benchmark train split (CPU).

The checkpoint is written to experiments/privacy_eval/artifacts/, never to models/.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np

from experiments.privacy_eval.guard_config import ROOT

EPOCHS = 3
LR = 3e-5
BATCH = 16
MAX_LEN = 160
SEED = 13


def _evaluate(model, tok, rows):
    import torch

    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(rows), 32):
            enc = tok([r["text"] for r in rows[i:i + 32]], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
            probs.append(torch.softmax(model(**enc).logits, -1)[:, 1].numpy())
    p = np.concatenate(probs)
    y = np.array([r["label"] for r in rows])
    pred = p >= 0.5
    tp, fp, fn = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
    return {"f1": 2 * tp / max(1, 2 * tp + fp + fn), "accuracy": float((pred == y).mean())}


def load_or_train(train, validation, ckpt: Path):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(10)
    if (ckpt / "config.json").is_file():
        tok = AutoTokenizer.from_pretrained(ckpt, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(ckpt, local_files_only=True).eval()
        return model, tok, json.loads((ckpt / "train_meta.json").read_text(encoding="utf-8"))

    random.seed(SEED)
    torch.manual_seed(SEED)
    base = ROOT / "models" / "bge-small"
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(base, num_labels=2, local_files_only=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * ((len(train) + BATCH - 1) // BATCH)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / steps))
    best, best_state, history = -1.0, None, []
    t0 = time.time()
    for epoch in range(EPOCHS):
        model.train()
        rows = train[:]
        random.shuffle(rows)
        for i in range(0, len(rows), BATCH):
            batch = rows[i:i + BATCH]
            enc = tok([r["text"] for r in batch], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
            loss = model(**enc, labels=torch.tensor([r["label"] for r in batch])).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
        val = _evaluate(model, tok, validation)
        history.append({"epoch": epoch + 1, **val, "elapsed_s": round(time.time() - t0, 1)})
        print("classifier epoch", history[-1], flush=True)
        if val["f1"] > best:
            best = val["f1"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    ckpt.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt)
    tok.save_pretrained(ckpt)
    meta = {"base": "models/bge-small", "epochs": EPOCHS, "lr": LR, "batch": BATCH, "max_len": MAX_LEN, "seed": SEED,
            "n_train": len(train), "n_validation": len(validation), "history": history,
            "selected_epoch": max(history, key=lambda h: h["f1"])["epoch"]}
    (ckpt / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return model, tok, meta
