"""GQA causal attention; mirrors model/attention.py (interleaved-pair RoPE rotated in fp32, no biases)."""
import jax.numpy as jnp
import numpy as np
from jax import lax


def dense(x, w, dtype):
    """torch Linear (weight [out,in]) under autocast: operands in `dtype`, result in `dtype`."""
    return jnp.einsum("...i,oi->...o", x.astype(dtype), w.astype(dtype))


def rms_norm(x, weight, eps=1e-5):
    xf = x.astype(jnp.float32)
    return xf * lax.rsqrt(jnp.mean(jnp.square(xf), -1, keepdims=True) + eps) * weight


def rope(x, theta):
    """x: [B,T,N,D]; rotates adjacent pairs (0::2, 1::2) exactly like the torch reference."""
    d = x.shape[-1]
    inv_freq = theta ** (-np.arange(0, d, 2, dtype=np.float32) / d)
    ang = jnp.arange(x.shape[1], dtype=jnp.float32)[:, None] * jnp.asarray(inv_freq)[None, :]
    c, s = jnp.cos(ang)[None, :, None, :], jnp.sin(ang)[None, :, None, :]
    xf = x.astype(jnp.float32)
    a, b = xf[..., 0::2], xf[..., 1::2]
    return jnp.stack((a * c - b * s, a * s + b * c), -1).reshape(x.shape).astype(x.dtype)


def attention(x, p, cfg, dtype):
    b, t, _ = x.shape
    h, kv = cfg.heads, cfg.kv_heads
    d, g = cfg.hidden_size // h, h // kv
    q = rope(dense(x, p["q"]["weight"], dtype).reshape(b, t, h, d), cfg.rope_theta)
    k = rope(dense(x, p["k"]["weight"], dtype).reshape(b, t, kv, d), cfg.rope_theta)
    v = dense(x, p["v"]["weight"], dtype).reshape(b, t, kv, d)
    q = q.reshape(b, t, kv, g, d)  # head index = kv*g + j  ==  torch repeat_interleave(g) on the kv axis
    scores = jnp.einsum("btkgd,bskd->bkgts", q, k, preferred_element_type=jnp.float32) * (d ** -0.5)
    causal = np.tril(np.ones((t, t), dtype=bool))
    scores = jnp.where(causal, scores, jnp.finfo(jnp.float32).min)
    probs = jnp.exp(scores - lax.stop_gradient(scores.max(-1, keepdims=True)))
    probs = (probs / probs.sum(-1, keepdims=True)).astype(dtype)
    y = jnp.einsum("bkgts,bskd->btkgd", probs, v).reshape(b, t, h * d)
    return dense(y, p["o"]["weight"], dtype)
