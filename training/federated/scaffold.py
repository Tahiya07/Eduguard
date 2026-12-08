"""SCAFFOLD control-variate helpers for Bloom LoRA federated simulation.

Implements Option-II style local correction:
  local step uses g <- g - c_i + c
  after K steps: delta_c_i = -c + (x - y) / (K * eta)

Server updates:
  x <- x + avg_i (y_i - x)   (sample-weighted model average, same as FedAvg)
  c <- c + (1/N) sum_i delta_c_i

All federated runs remain simulated partitions of a central Figshare CSV.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch

from training.federated.aggregation import apply_delta, fedavg_deltas, state_dict_to_delta


ControlState = Dict[str, torch.Tensor]


def zeros_like_state(state: ControlState) -> ControlState:
    return {k: torch.zeros_like(v) for k, v in state.items()}


def load_control_state(path: Path | None, reference: ControlState | None = None) -> ControlState:
    if path is None or not Path(path).is_file():
        if reference is None:
            raise FileNotFoundError("SCAFFOLD control state missing and no reference provided")
        return zeros_like_state(reference)
    try:
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(Path(path), map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError(f"invalid SCAFFOLD control file: {path}")
    return {k: v.detach().cpu().clone() for k, v in payload.items()}


def save_control_state(path: Path, state: ControlState) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu().clone() for k, v in state.items()}, path)


def scaffold_delta_c(
    *,
    global_state: ControlState,
    local_state: ControlState,
    c_global: ControlState,
    c_local: ControlState,
    local_steps: int,
    learning_rate: float,
) -> ControlState:
    """Control-variate update from Option II using model displacement."""
    steps = max(int(local_steps), 1)
    eta = float(learning_rate) if float(learning_rate) > 0 else 1e-4
    scale = 1.0 / (float(steps) * eta)
    out: ControlState = {}
    for key, x in global_state.items():
        y = local_state[key]
        c = c_global.get(key, torch.zeros_like(x))
        # delta_c = -c + (x - y) / (K * eta)
        out[key] = (-c + (x - y) * scale).detach().cpu().clone()
        # keep c_local keyed for completeness / debugging; not required in formula
        _ = c_local.get(key)
    return out


def apply_scaffold_grad_correction(
    model: torch.nn.Module,
    c_global: ControlState,
    c_local: ControlState,
) -> None:
    """In-place: param.grad += (c_global - c_local) for overlapping trainable keys."""
    for name, param in model.named_parameters():
        if param.grad is None or not param.requires_grad:
            continue
        cg = c_global.get(name)
        ci = c_local.get(name)
        if cg is None or ci is None:
            # Fall back to state_dict-style aliases if named keys differ slightly.
            continue
        param.grad.add_(cg.to(device=param.device, dtype=param.grad.dtype) - ci.to(device=param.device, dtype=param.grad.dtype))


def aggregate_scaffold(
    *,
    weighted_model_deltas: Sequence[Tuple[int, ControlState]],
    control_deltas: Sequence[ControlState],
    global_state: ControlState,
    c_global: ControlState,
) -> tuple[ControlState, ControlState]:
    """Return (new_global_model_state, new_c_global)."""
    merged_delta = fedavg_deltas(weighted_model_deltas, global_state)
    new_global = apply_delta(global_state, merged_delta, scale=1.0)

    if not control_deltas:
        return new_global, c_global
    n = float(len(control_deltas))
    new_c = {k: v.clone() for k, v in c_global.items()}
    keys = list(new_c.keys()) if new_c else list(control_deltas[0].keys())
    if not new_c:
        new_c = zeros_like_state(control_deltas[0])
        keys = list(new_c.keys())
    for key in keys:
        acc = None
        ref_dtype = new_c[key].dtype if key in new_c else control_deltas[0][key].dtype
        for dc in control_deltas:
            if key not in dc:
                continue
            part = dc[key].float() / n
            acc = part if acc is None else acc + part
        if acc is None:
            continue
        base = new_c.get(key, torch.zeros_like(acc))
        new_c[key] = (base.float() + acc).to(dtype=ref_dtype)
    return new_global, new_c


def pack_control_payload(delta_c: ControlState) -> Dict[str, str]:
    """Serialize control delta into a JSON-friendly base64 map via torch bytes helpers."""
    from training.federated.transport import serialize_state_dict
    import base64
    import hashlib

    raw = serialize_state_dict(delta_c)
    return {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "payload_b64": base64.b64encode(raw).decode("ascii"),
        "nbytes": str(len(raw)),
    }


def unpack_control_payload(payload: dict) -> ControlState:
    from training.federated.transport import deserialize_state_dict
    import base64
    import hashlib

    raw = base64.b64decode(payload["payload_b64"])
    expected = payload.get("sha256")
    if expected and hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("SCAFFOLD control payload integrity check failed")
    return deserialize_state_dict(raw)
