"""AdamW + warmup/cosine schedule equivalent to train.py + training/scheduler.py."""
import jax.numpy as jnp
import optax
from .tree import map_named, no_weight_decay


def cosine(peak, minimum, warmup, total):
    """lr(step) where `step` counts completed optimizer steps (LambdaLR semantics: first update uses step 0)."""
    def schedule(step):
        step = jnp.asarray(step, jnp.float32)
        warm = (step + 1) / max(1, warmup)
        fraction = jnp.clip((step - warmup) / max(1, total - warmup), 0.0, 1.0)
        floor = minimum / peak
        return peak * jnp.where(step < warmup, warm, floor + (1 - floor) * (1 + jnp.cos(jnp.pi * fraction)) / 2)
    return schedule


def make_optimizer(t):
    schedule = cosine(t["learning_rate"], t["min_lr"], t["warmup_steps"], t["max_steps"])
    tx = optax.chain(
        optax.clip_by_global_norm(t["grad_clip"]),
        optax.adamw(schedule, b1=t["betas"][0], b2=t["betas"][1], eps=1e-8, weight_decay=t["weight_decay"],
                    mask=lambda params: map_named(lambda n, _: not no_weight_decay(n), params)),
    )
    return tx, schedule
