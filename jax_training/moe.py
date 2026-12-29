"""Static-shape top-k MoE. Router/softmax/losses are fp32 and identical to model/moe.py; dispatch replaces
`torch.where(ids == i)` with fixed-capacity buffers so every shape is a function of the config only."""
import math
import jax
import jax.numpy as jnp
from jax import lax


def capacity(tokens, top_k, experts, capacity_factor):
    """Slots per expert per sequence. capacity_factor <= 0 or >= experts/top_k gives C == tokens (dropless)."""
    if capacity_factor <= 0:
        return tokens
    c = math.ceil(capacity_factor * tokens * top_k / experts)
    return min(tokens, -(-c // 8) * 8)


def route(flat, router_w, top_k):
    """flat [N,H] -> fp32 router outputs. Matches the autocast-disabled block of model/moe.py."""
    n = router_w.shape[0]
    logits = jnp.einsum("nh,eh->ne", flat.astype(jnp.float32), router_w.astype(jnp.float32),
                        precision=lax.Precision.HIGHEST)
    probs = jax.nn.softmax(logits, -1)
    weights, ids = lax.top_k(probs, top_k)
    weights = weights / weights.sum(-1, keepdims=True)
    counts = jax.nn.one_hot(ids, n, dtype=jnp.float32).mean((0, 1))  # integer path: no gradient, like torch
    balance = n * (probs.mean(0) * counts).sum()
    z = jnp.square(jax.nn.logsumexp(logits, -1)).mean()
    return weights, ids, counts, balance, z


def _dispatch(x, ids, weights, gate, up, down, cap, dtype):
    """One sequence. x [T,H] fp32, ids/weights [T,k]. Returns ([T,H] fp32, dropped-assignment fraction)."""
    t, k = ids.shape
    e = gate.shape[0]
    a_exp = ids.T.reshape(-1)                     # assignment order: all 1st choices, then all 2nd choices...
    a_tok = jnp.tile(jnp.arange(t, dtype=jnp.int32), k)
    a_w = weights.T.reshape(-1)
    onehot = jax.nn.one_hot(a_exp, e, dtype=jnp.int32)
    pos = ((jnp.cumsum(onehot, 0) - 1) * onehot).sum(-1)   # rank of the assignment inside its expert
    keep = pos < cap
    slot = jnp.where(keep, a_exp * cap + pos, e * cap)     # e*cap is out of range -> dropped by mode="drop"
    tok_idx = jnp.zeros(e * cap, jnp.int32).at[slot].set(a_tok, mode="drop")
    buf_w = jnp.zeros(e * cap, jnp.float32).at[slot].set(a_w, mode="drop")  # padding slots keep weight 0
    xe = x[tok_idx].reshape(e, cap, -1).astype(dtype)
    hidden = jax.nn.silu(jnp.einsum("ech,eih->eci", xe, gate.astype(dtype))) * \
        jnp.einsum("ech,eih->eci", xe, up.astype(dtype))
    ye = jnp.einsum("eci,ehi->ech", hidden, down.astype(dtype)).astype(jnp.float32)
    ye = ye * buf_w.reshape(e, cap, 1)
    out = jnp.zeros((t, x.shape[-1]), jnp.float32).at[tok_idx].add(ye.reshape(e * cap, -1))
    return out, (~keep).mean(dtype=jnp.float32)


def moe(x, p, cfg, dtype, capacity_factor):
    """x [B,T,H] -> (out [B,T,H] fp32, balance, router_z, counts [E], dropped_fraction)."""
    b, t, h = x.shape
    flat = x.reshape(b * t, h)
    weights, ids, counts, balance, z = route(flat, p["router"]["weight"], cfg.top_k)
    cap = capacity(t, cfg.top_k, cfg.experts, capacity_factor)
    ex = p["experts"]
    out, dropped = jax.vmap(lambda xs, i, w: _dispatch(xs, i, w, ex["gate"]["weight"], ex["up"]["weight"],
                                                    ex["down"]["weight"], cap, dtype))(
        x.astype(jnp.float32), ids.reshape(b, t, -1), weights.reshape(b, t, -1))
    return out, balance, z, counts, dropped.mean()
