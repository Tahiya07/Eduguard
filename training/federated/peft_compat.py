"""Load peft adapters across version skew (strip unknown adapter_config keys)."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any, List

from peft import LoraConfig, PeftModel


def sanitize_adapter_config(adapter_dir: Path | str) -> List[str]:
    """Drop LoraConfig keys unsupported by the installed peft. Returns dropped names."""
    path = Path(adapter_dir) / "adapter_config.json"
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    if not isinstance(data, dict):
        return []

    allowed = set(inspect.signature(LoraConfig.__init__).parameters) - {"self"}
    dropped = sorted(k for k in data if k not in allowed)
    if not dropped:
        return []

    cleaned = {k: v for k, v in data.items() if k in allowed}
    path.write_text(json.dumps(cleaned, indent=2) + "\n", encoding="utf-8")
    return dropped


def load_peft_model(base: Any, adapter_dir: Path | str, *, is_trainable: bool = True) -> PeftModel:
    """``PeftModel.from_pretrained`` after scrubbing newer-only adapter_config fields."""
    dropped = sanitize_adapter_config(adapter_dir)
    if dropped:
        print(f"[peft] stripped unsupported adapter_config keys for installed peft: {dropped}")
    return PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=is_trainable)
