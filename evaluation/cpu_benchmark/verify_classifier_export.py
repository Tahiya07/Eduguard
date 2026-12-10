"""Provenance check: is the packaged FP16 classifier the FP16 export of the FP32 FedProx r20 source?

Re-runs the conversion of scripts/export_classifier_fp16.py in memory (nothing is written) and compares
the resulting model.safetensors and config.json bytes with the SHA-256 values in artifacts.lock.json.
Needs the FP32 source folder (1.98 GB) and about 3.5 GB of free RAM. Optional: the benchmark's identity
check is the SHA-256 of the packaged files; this script links those files to the training output.

    python -m evaluation.cpu_benchmark.verify_classifier_export --source models/qwen_bloom_federated0.5B_fedprox_iid_r20_best_r20_merged
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from evaluation.cpu_benchmark.artifacts import load_lock, sha256_file


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="FP32 source folder of the FedProx r20 merged classifier")
    args = ap.parse_args()
    src = Path(args.source)
    art = load_lock()["artifacts"]["bloom_classifier"]
    expected = {Path(e["path"]).name: e["sha256"] for e in art["files"]}
    prov = art["provenance"]

    weights = src / "model.safetensors"
    src_sha = sha256_file(weights)
    print(f"source model.safetensors sha256 {src_sha} "
          f"({'matches' if src_sha == prov['source_model_safetensors_sha256'] else 'DOES NOT match'} the lock's provenance)")

    import torch
    from safetensors.torch import load_file, save

    state = load_file(str(weights))
    blob = save({k: (v.to(torch.float16) if v.is_floating_point() else v).contiguous() for k, v in state.items()},
                metadata={"format": "pt"})
    del state
    results = {"model.safetensors": hashlib.sha256(blob).hexdigest() == expected["model.safetensors"]}
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    cfg["torch_dtype"] = "float16"
    cfg.pop("dtype", None)
    text = json.dumps(cfg, indent=2).encode("utf-8")
    # Path.write_text in the export script writes os.linesep, so a package built on Windows has CRLF.
    results["config.json"] = any(hashlib.sha256(v).hexdigest() == expected["config.json"]
                                 for v in (text, text.replace(b"\n", b"\r\n")))
    for name in expected:
        if name not in results and (src / name).is_file():
            results[name] = sha256_file(src / name) == expected[name]
    for name, ok in results.items():
        print(f"{'OK ' if ok else 'FAIL'} {name}: re-derived from source {'matches' if ok else 'differs from'} the packaged file")
    return 0 if src_sha == prov["source_model_safetensors_sha256"] and all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
