# JAX / TPU training

Parallel to the PyTorch stack (kept for Mac/Windows inference and parity tests). Same YAML schema, same
`uint16` shards + `manifest.json`.

    pip install -r requirements-tpu.txt
    python train_jax.py --config configs/training_tpu.yaml            # new run
    python train_jax.py --config configs/training_tpu.yaml --resume   # latest checkpoint in checkpoint_dir
    python scripts/export_jax_to_safetensors.py --config configs/training_tpu.yaml \
        --checkpoint-dir gs://one-billion-parameter-model-data/checkpoints/run1 --out model.safetensors \
        --torch-checkpoint-dir checkpoints        # then: python -m inference.generate "..."

* **Parameters**: fp32 masters; dotted pytree path == torch `state_dict` key minus layer/expert index
  (`blocks.attn.q.weight` is `[L,out,in]`, `blocks.moe.experts.gate.weight` is `[L,E,I,H]`).
  `jax_training/convert.py` maps both ways. Compute is bf16; residual stream, router, norms, softmax, loss,
  gradient accumulation and AdamW state are fp32.
* **MoE**: static-shape, capacity based, per sequence (`jax.capacity_factor`, default 1.25). Overflow
  assignments are dropped (`dropped_fraction` is logged). `capacity_factor >= experts/top_k` is exactly dropless;
  validation always runs dropless. The PyTorch reference is dropless, so training loss differs slightly when
  tokens are dropped.
* **Batch**: tokens/step = `seq_len*micro_batch*grad_accum` from the YAML (262,144). Accumulation steps =
  that / (`jax.micro_batch_per_device` x devices) via `lax.scan`; one gradient all-reduce per step.
  Balance/z/utilization are measured per device microbatch and averaged.
* **Checkpoints**: Orbax, async, local or `gs://` (`step_000000500/{params,opt_state,meta}`; meta has step,
  token cursor, RNG key and the config/data signature). SIGINT/SIGTERM finish the current step, write a
  blocking checkpoint and exit. `--resume` is required to continue in a non-empty checkpoint dir.
* **Memory**: params + grads + Adam are replicated per chip (~16 GB fp32 for this model) before activations;
  fine on v5p (95 GB), tight on v6e (32 GB). Spot preemption gives 30 s and the emergency checkpoint is
  ~12 GB (params + optimizer), so measure GCS write time on the real VM.
