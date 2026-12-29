"""JAX/TPU trainer. Same YAML + shard format as train.py; SPMD data parallel over jax.devices().

  python train_jax.py --config configs/training_tpu.yaml [--resume]
"""
import argparse
import hashlib
import json
import math
import time
import jax
import jax.numpy as jnp
from jax_training import fsio
from jax_training.checkpoint import Checkpointer, abstract_like
from jax_training.config import batch_plan, load_config
from jax_training.data import Prefetcher, TokenStream
from jax_training.model import init_params, parameter_counts
from jax_training.optim import make_optimizer
from jax_training.step import batch_sharding, make_eval_step, make_mesh, make_train_step, replicated
from training.signals import Shutdown  # torch-free: just SIGINT/SIGTERM -> flag

DTYPES = {"bfloat16": jnp.bfloat16, "float32": jnp.float32}


def evaluate(eval_step, params, streams, seq, batches, group, sharding):
    """Per-domain loss on the same fixed slice as evaluation/perplexity.py; returns domain + macro-mean loss."""
    domains = {}
    for name, stream in streams.items():
        stream.cursor, values = 0, []
        for _ in range(batches // group):
            if stream.cursor + group * seq + 1 > stream.ends[-1]:
                break
            x, y = stream.batch(group, seq)
            loss = float(eval_step(params, jax.device_put(x, sharding), jax.device_put(y, sharding)))
            values += [loss] * group
        if values:
            loss = sum(values) / len(values)
            domains[name] = {"val_loss": loss, "perplexity": math.exp(min(loss, 80)), "tokens": len(values) * seq}
    if not domains:
        return {}
    mean = sum(v["val_loss"] for v in domains.values()) / len(domains)
    return {"val_loss": mean, "perplexity": math.exp(min(mean, 80)), "domains": domains}


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/training_tpu.yaml")
    p.add_argument("--resume", action="store_true", help="resume from the latest checkpoint in checkpoint_dir")
    p.add_argument("--checkpoint-dir", help="override training.checkpoint_dir (local or gs://)")
    p.add_argument("--manifest", help="override data.manifest (local or gs://)")
    p.add_argument("--tokenizer", help="override data.tokenizer (local or gs://)")
    p.add_argument("--stop-after-steps", type=int, help="exit cleanly (with a checkpoint) once this step is reached")
    return p.parse_args(argv)


def run(args, shutdown=None):
    rc = load_config(args.config)
    t, d, jx, mc = rc.training, rc.data, rc.jax, rc.model
    manifest_path = args.manifest or d["manifest"]
    tokenizer_path = args.tokenizer or d["tokenizer"]
    ckpt_dir = args.checkpoint_dir or t["checkpoint_dir"]
    dtype = DTYPES[t["dtype"]]

    devices = jax.devices()
    mesh = make_mesh(devices)
    plan = batch_plan(t, jx, len(devices))
    print(f"devices: {len(devices)} x {devices[0].platform}; accum={plan.accum} "
          f"sequences/microbatch={plan.micro_global} tokens/step={plan.tokens}", flush=True)

    stream = TokenStream(manifest_path, "train")
    domains = sorted(d["mix"])
    val = {name: TokenStream(manifest_path, "val", name) for name in domains}
    target = plan.tokens * t["max_steps"]
    if target != d["target_train_tokens"] or stream.ends[-1] != target + 1:
        raise ValueError("One-pass budget mismatch")
    manifest, tokenizer = fsio.read_bytes(manifest_path), fsio.read_bytes(tokenizer_path)
    m = json.loads(manifest)
    if m["tokenizer_sha256"] != hashlib.sha256(tokenizer).hexdigest():
        raise ValueError("Tokenizer mismatch")
    if {k: round(v, 6) for k, v in m["mix"].items()} != {k: round(v, 6) for k, v in d["mix"].items()}:
        raise ValueError("Data mix mismatch")
    signature = hashlib.sha256(rc.raw + manifest + tokenizer).hexdigest()

    optimizer, schedule = make_optimizer(t)
    rep = replicated(mesh)
    ckpt = Checkpointer(ckpt_dir, t["keep_last"], jx.keep_period, jx.async_checkpointing)
    latest = ckpt.latest_step()
    if latest is not None and not args.resume:
        raise RuntimeError(f"{ckpt_dir} already holds checkpoints (latest step {latest}); pass --resume or use a new dir")

    key = jax.random.PRNGKey(t["seed"])
    abstract_params = jax.eval_shape(lambda k: init_params(mc, k), key)
    abstract_opt = jax.eval_shape(optimizer.init, abstract_params)
    if args.resume and latest is not None:
        params, opt_state, meta = ckpt.restore(latest, abstract_like(abstract_params, rep),
                                               abstract_like(abstract_opt, rep))
        if meta["signature"] != signature:
            raise ValueError("Config or dataset changed")
        step, key = meta["step"], jnp.asarray(meta["rng"], dtype=jnp.uint32)
        if meta["cursor"] != step * plan.tokens:
            raise ValueError("Checkpoint cursor mismatch")
        print(f"resumed from step {step}", flush=True)
    else:
        params = jax.jit(init_params, static_argnums=0, out_shardings=rep)(mc, key)
        opt_state = jax.jit(optimizer.init, out_shardings=rep)(params)
        step = 0
    print("total, active parameters:", parameter_counts(mc), flush=True)

    remat = bool(t["activation_checkpointing"])
    train_step = make_train_step(mc, mesh, optimizer, schedule, accum=plan.accum, dtype=dtype,
                                 capacity_factor=jx.capacity_factor, remat=remat, remat_policy=jx.remat_policy)
    group = len(devices) if t["eval_batches"] % len(devices) == 0 else 1
    eval_step, eval_sharding = make_eval_step(mc, mesh, dtype=dtype, sharded=group > 1,
                                              capacity_factor=jx.eval_capacity_factor or 0.0)

    def save(force=False):
        meta = {"step": step, "cursor": step * plan.tokens, "signature": signature, "rng": [int(v) for v in key]}
        ckpt.save(step, params, opt_state, meta, force=force)

    stop = shutdown or Shutdown()
    stop_at = min(t["max_steps"], args.stop_after_steps or t["max_steps"])
    stream.cursor = step * plan.tokens
    batches = Prefetcher(stream, plan, t["seq_len"], max(0, stop_at - step), batch_sharding(mesh), jx.prefetch)
    try:
        while step < stop_at and not stop.requested:
            start = time.monotonic()
            x, y = next(batches)
            params, opt_state, stats = train_step(params, opt_state, x, y)
            stats = jax.device_get(stats)  # also the per-step host sync
            step += 1
            if not math.isfinite(float(stats["grad_norm"])):
                raise FloatingPointError(f"non-finite gradient norm at step {step}; update was skipped")
            if step % jx.log_every == 0 or step == 1:
                print(json.dumps({"step": step, "tokens": step * plan.tokens, "lm_loss": float(stats["lm_loss"]),
                                  "lr": float(schedule(step)), "grad_norm": float(stats["grad_norm"]),
                                  "tokens_per_second": plan.tokens / (time.monotonic() - start),
                                  "expert_utilization": stats["utilization"].mean(0).tolist(),
                                  "balance": float(stats["balance"]), "router_z": float(stats["router_z"]),
                                  "dropped_fraction": float(stats["dropped"])}), flush=True)
            if step % t["checkpoint_every"] == 0 or step == t["max_steps"]:
                save()  # async: training continues while shards are written
            if not stop.requested and step % t["eval_every"] == 0:
                print(json.dumps({"step": step, **evaluate(eval_step, params, val, t["seq_len"], t["eval_batches"],
                                                           group, eval_sharding)}), flush=True)
        if step and step < t["max_steps"]:  # SIGINT/SIGTERM (spot preemption) or --stop-after-steps
            save(force=True)
            print(json.dumps({"event": "final_checkpoint", "step": step, "signal": bool(stop.requested)}), flush=True)
    finally:
        batches.close()
        ckpt.close()  # blocks until every in-flight (async) write has been committed
    return {"step": step, "cursor": step * plan.tokens}


def main(argv=None):
    return run(parse(argv))


if __name__ == "__main__":
    main()
