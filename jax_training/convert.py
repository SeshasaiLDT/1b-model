"""Lossless JAX pytree <-> PyTorch state_dict mapping (numpy only; no torch import)."""
import re
import numpy as np
from .tree import named_leaves

_EXPERT = re.compile(r"^blocks\.moe\.experts\.")


def _np(v):
    if hasattr(v, "detach"):
        v = v.detach().cpu().float().numpy()
    return np.asarray(v)


def to_torch_state_dict(params):
    """{'blocks.attn.q.weight': [L,...]} -> {'blocks.3.attn.q.weight': [...]}; experts -> blocks.{i}.moe.experts.{e}.*"""
    out = {}
    for name, arr in named_leaves(params):
        arr = _np(arr)
        if not name.startswith("blocks."):
            out[name] = arr
            continue
        rest = name[len("blocks."):]
        for i in range(arr.shape[0]):
            if _EXPERT.match(name):
                sub = rest[len("moe.experts."):]
                for e in range(arr.shape[1]):
                    out[f"blocks.{i}.moe.experts.{e}.{sub}"] = arr[i, e]
            else:
                out[f"blocks.{i}.{rest}"] = arr[i]
    return out


def from_torch_state_dict(sd, cfg):
    """Inverse of to_torch_state_dict; returns a float32 numpy pytree with the structure of init_params."""
    L, E = cfg.layers, cfg.experts
    sd = {k: _np(v).astype(np.float32) for k, v in sd.items()}

    def stack(fmt):
        return np.stack([sd[fmt.format(i=i)] for i in range(L)])

    def stack_experts(leaf):
        return np.stack([np.stack([sd[f"blocks.{i}.moe.experts.{e}.{leaf}.weight"] for e in range(E)])
                         for i in range(L)])

    return {
        "embedding": {"weight": sd["embedding.weight"]},
        "blocks": {
            "norm1": {"weight": stack("blocks.{i}.norm1.weight")},
            "norm2": {"weight": stack("blocks.{i}.norm2.weight")},
            "attn": {k: {"weight": stack("blocks.{i}.attn." + k + ".weight")} for k in ("q", "k", "v", "o")},
            "moe": {"router": {"weight": stack("blocks.{i}.moe.router.weight")},
                    "experts": {k: {"weight": stack_experts(k)} for k in ("gate", "up", "down")}},
        },
        "norm": {"weight": sd["norm.weight"]},
    }
