"""Config loading. Reuses the YAML schema of configs/training.yaml unchanged; JAX-only knobs live in an
optional top-level `jax:` section so the PyTorch code (ModelConfig(**cfg['model'])) keeps working."""
from dataclasses import dataclass, fields
import yaml
from .fsio import read_bytes


@dataclass(frozen=True)
class ModelConfig:  # field-for-field copy of model.transformer.ModelConfig (kept torch-free)
    vocab_size: int = 32768
    hidden_size: int = 768
    layers: int = 24
    heads: int = 12
    kv_heads: int = 4
    expert_size: int = 2048
    experts: int = 8
    top_k: int = 2
    context: int = 4096
    rope_theta: float = 10000
    balance_coef: float = 0.01
    z_coef: float = 0.001


@dataclass(frozen=True)
class JaxOptions:
    capacity_factor: float = 1.25          # MoE expert capacity = factor * tokens*top_k/experts (per sequence)
    eval_capacity_factor: float = 0.0      # 0 => dropless (capacity == sequence length) for validation
    micro_batch_per_device: int = 1        # sequences per device per accumulation step
    remat_policy: str = "nothing_saveable"  # used when training.activation_checkpointing is true
    async_checkpointing: bool = True
    keep_period: int = 10000               # checkpoints at multiples of this step are never deleted
    log_every: int = 10
    prefetch: int = 2


@dataclass
class RunConfig:
    raw: bytes
    model: ModelConfig
    training: dict
    data: dict
    jax: JaxOptions


def _build(cls, values, section):
    allowed = {f.name for f in fields(cls)}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"Unknown keys in `{section}`: {sorted(unknown)}")
    return cls(**values)


def load_config(path):
    raw = read_bytes(path)
    cfg = yaml.safe_load(raw)
    return RunConfig(raw, _build(ModelConfig, cfg["model"], "model"), cfg["training"], cfg["data"],
                     _build(JaxOptions, cfg.get("jax") or {}, "jax"))


@dataclass(frozen=True)
class BatchPlan:
    accum: int            # lax.scan length (microbatches per optimizer step)
    micro_global: int     # sequences per microbatch across all devices
    sequences: int        # sequences per optimizer step
    tokens: int           # tokens per optimizer step (== seq_len*micro_batch*grad_accum of the YAML)


def batch_plan(training, jax_opts, n_devices):
    """Global batch stays seq_len*micro_batch*grad_accum tokens whatever the device count / per-chip microbatch."""
    sequences = training["micro_batch"] * training["grad_accum"]
    micro_global = jax_opts.micro_batch_per_device * n_devices
    if sequences % micro_global:
        raise ValueError(f"{sequences} sequences/step is not divisible by micro_batch_per_device "
                         f"({jax_opts.micro_batch_per_device}) x devices ({n_devices})")
    return BatchPlan(sequences // micro_global, micro_global, sequences, sequences * training["seq_len"])
