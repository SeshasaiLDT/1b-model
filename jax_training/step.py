"""SPMD train/eval steps. Data parallel over a 1-D "data" mesh: every device scans its local microbatches,
accumulating fp32 grads, and one pmean per optimizer step synchronises them (not one per microbatch)."""
import functools
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import lax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from .model import cast_for_compute, forward

AXIS = "data"


def make_mesh(devices=None):
    return Mesh(np.array(devices if devices is not None else jax.devices()), (AXIS,))


def replicated(mesh):
    return NamedSharding(mesh, P())


def batch_sharding(mesh):
    """Training batches are [accum, sequences, seq_len]; sequences are split across devices."""
    return NamedSharding(mesh, P(None, AXIS, None))


def make_train_step(cfg, mesh, optimizer, schedule, *, accum, dtype, capacity_factor, remat, remat_policy):
    def local(params, x, y):  # x,y: [accum, local_sequences, T]
        cp = cast_for_compute(params, dtype)

        def micro(carry, xy):
            grads, stats = carry

            def loss_fn(p):
                out = forward(p, cfg, xy[0], xy[1], dtype=dtype, capacity_factor=capacity_factor,
                              remat=remat, remat_policy=remat_policy)
                return out["loss"] / accum, out

            (_, out), g = jax.value_and_grad(loss_fn, has_aux=True)(cp)
            grads = jax.tree.map(lambda a, b: a + b.astype(jnp.float32), grads, g)
            new = {k: out[k] / accum for k in stats}
            return (grads, jax.tree.map(jnp.add, stats, new)), None

        zeros = jax.tree.map(jnp.zeros_like, params)
        L, E = cfg.layers, cfg.experts
        stats0 = {"lm_loss": jnp.zeros(()), "balance": jnp.zeros(()), "router_z": jnp.zeros(()),
                  "dropped": jnp.zeros(()), "utilization": jnp.zeros((L, E))}
        (grads, stats), _ = lax.scan(micro, (zeros, stats0), (x, y))
        return lax.pmean(grads, AXIS), lax.pmean(stats, AXIS)

    sharded = jax.shard_map(local, mesh=mesh, in_specs=(P(), P(None, AXIS, None), P(None, AXIS, None)),
                            out_specs=(P(), P()), check_vma=False)

    @functools.partial(jax.jit, donate_argnums=(0, 1))
    def train_step(params, opt_state, x, y):
        grads, stats = sharded(params, x, y)
        gnorm = optax.tree.norm(grads)

        def apply(_):
            updates, new_state = optimizer.update(grads, opt_state, params)
            return optax.apply_updates(params, updates), new_state

        # A non-finite gradient leaves params/opt_state untouched; the host raises on the reported grad_norm.
        params_new, state_new = lax.cond(jnp.isfinite(gnorm), apply, lambda _: (params, opt_state), None)
        return params_new, state_new, {**stats, "grad_norm": gnorm}

    return train_step


def make_eval_step(cfg, mesh, *, dtype, capacity_factor, sharded):
    """Mean lm_loss of a [n, T] batch. sharded=False replicates the batch (for n not divisible by #devices)."""
    spec = P(AXIS, None) if sharded else P()

    def local(params, x, y):
        out = forward(cast_for_compute(params, dtype), cfg, x, y, dtype=dtype, capacity_factor=capacity_factor)
        return lax.pmean(out["lm_loss"], AXIS) if sharded else out["lm_loss"]

    fn = jax.shard_map(local, mesh=mesh, in_specs=(P(), spec, spec), out_specs=P(), check_vma=False)
    return jax.jit(fn), NamedSharding(mesh, spec)
