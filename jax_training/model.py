"""Pure-JAX transformer mirroring model/transformer.py. Layers are stacked on a leading axis and run with
lax.scan; the dotted pytree path equals the torch state_dict key without the {layer}/{expert} indices."""
import jax
import jax.numpy as jnp
import optax
from jax import lax
from .attention import attention, rms_norm
from .moe import moe
from .tree import keep_fp32, map_named

_POLICIES = {
    "nothing_saveable": jax.checkpoint_policies.nothing_saveable,
    "dots_saveable": jax.checkpoint_policies.dots_saveable,
    "dots_with_no_batch_dims_saveable": jax.checkpoint_policies.dots_with_no_batch_dims_saveable,
    "everything_saveable": jax.checkpoint_policies.everything_saveable,
}


def init_params(cfg, key):
    """float32 master weights; same init as the torch model (std .02, residual outputs scaled by 1/sqrt(2L))."""
    if not 1 <= cfg.top_k <= cfg.experts:
        raise ValueError("Invalid top_k")
    if cfg.hidden_size % cfg.heads or cfg.heads % cfg.kv_heads or (cfg.hidden_size // cfg.heads) % 2:
        raise ValueError("Invalid attention geometry")
    L, E, H, I, V = cfg.layers, cfg.experts, cfg.hidden_size, cfg.expert_size, cfg.vocab_size
    kvd = cfg.kv_heads * (H // cfg.heads)
    std, std_o = 0.02, 0.02 / (2 * L) ** 0.5
    ks = iter(jax.random.split(key, 9))

    def normal(shape, s=std):
        return s * jax.random.normal(next(ks), shape, jnp.float32)

    return {
        "embedding": {"weight": normal((V, H))},
        "blocks": {
            "norm1": {"weight": jnp.ones((L, H), jnp.float32)},
            "norm2": {"weight": jnp.ones((L, H), jnp.float32)},
            "attn": {"q": {"weight": normal((L, H, H))}, "k": {"weight": normal((L, kvd, H))},
                     "v": {"weight": normal((L, kvd, H))}, "o": {"weight": normal((L, H, H), std_o)}},
            "moe": {"router": {"weight": normal((L, E, H))},
                    "experts": {"gate": {"weight": normal((L, E, I, H))}, "up": {"weight": normal((L, E, I, H))},
                                "down": {"weight": normal((L, E, H, I), std_o)}}},
        },
        "norm": {"weight": jnp.ones((H,), jnp.float32)},
    }


def cast_for_compute(params, dtype):
    """bf16 compute copy of the fp32 masters (router, norms and embedding stay fp32)."""
    return map_named(lambda n, x: x if keep_fp32(n) else x.astype(dtype), params)


def _block(x, lp, cfg, dtype, capacity_factor):
    x = x + attention(rms_norm(x, lp["norm1"]["weight"]), lp["attn"], cfg, dtype)
    y, balance, z, counts, dropped = moe(rms_norm(x, lp["norm2"]["weight"]), lp["moe"], cfg, dtype, capacity_factor)
    return x + y, (balance, z, counts, dropped)


def forward(params, cfg, ids, targets=None, *, dtype=jnp.bfloat16, capacity_factor=1.25, remat=False,
            remat_policy="nothing_saveable"):
    """params must already be in compute form (see cast_for_compute). Returns the same fields as torch's forward
    ("logits", "balance", "router_z", "utilization" [L,E], and "lm_loss"/"loss" with targets) plus "dropped"."""
    if ids.shape[1] > cfg.context:
        raise ValueError("Context exceeded")
    emb = params["embedding"]["weight"]
    x = emb[ids].astype(jnp.float32)  # fp32 residual stream, as under torch autocast

    def body(h, lp):
        return _block(h, lp, cfg, dtype, capacity_factor)

    if remat:
        body = jax.checkpoint(body, policy=_POLICIES[remat_policy], prevent_cse=False)
    x, (balance, z, counts, dropped) = lax.scan(body, x, params["blocks"])
    logits = jnp.einsum("bth,vh->btv", rms_norm(x, params["norm"]["weight"]).astype(dtype), emb.astype(dtype),
                        preferred_element_type=jnp.float32)
    out = {"logits": logits, "balance": balance.mean(), "router_z": z.mean(), "utilization": counts,
           "dropped": dropped.mean()}
    if targets is not None:
        out["lm_loss"] = optax.softmax_cross_entropy_with_integer_labels(logits, targets).mean()
        out["loss"] = out["lm_loss"] + cfg.balance_coef * out["balance"] + cfg.z_coef * out["router_z"]
    return out


def parameter_counts(cfg):
    L, E, H, I, V = cfg.layers, cfg.experts, cfg.hidden_size, cfg.expert_size, cfg.vocab_size
    kvd = cfg.kv_heads * (H // cfg.heads)
    expert = L * E * 3 * H * I
    total = V * H + H + L * (2 * H + 2 * H * H + 2 * kvd * H + E * H) + expert
    return total, total - expert + expert * cfg.top_k // E
