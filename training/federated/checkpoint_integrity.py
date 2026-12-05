"""Canonical tensor-state fingerprints for serialized federated checkpoints."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def canonical_model_state_hash(model_safetensors: str | Path) -> str:
    """Hash model tensor content independently of JSON/tokenizer serialization.

    The digest covers sorted state-dict keys, dtype, shape, and raw tensor bytes.
    It intentionally excludes config and tokenizer files; callers should verify
    those separately when complete checkpoint identity is required.
    """
    from safetensors import safe_open
    import torch

    digest = hashlib.sha256()
    with safe_open(str(model_safetensors), framework="pt", device="cpu") as checkpoint:
        for key in sorted(checkpoint.keys()):
            tensor = checkpoint.get_tensor(key).detach().contiguous()
            digest.update(key.encode("utf-8") + b"\0")
            digest.update(str(tensor.dtype).encode("ascii") + b"\0")
            digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii") + b"\0")
            digest.update(tensor.view(torch.uint8).numpy().tobytes(order="C"))
            del tensor
    return digest.hexdigest()
