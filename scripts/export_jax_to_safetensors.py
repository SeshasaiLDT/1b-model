"""Convert a JAX/Orbax checkpoint (local or gs://) into weights for the PyTorch model/ + inference/generate.py.

  python scripts/export_jax_to_safetensors.py --config configs/training_tpu.yaml \
      --checkpoint-dir gs://bucket/checkpoints/run1 --out model.safetensors \
      [--step N] [--torch-checkpoint-dir checkpoints]

--out writes a float32 safetensors file whose keys/shapes equal model.transformer.Transformer().state_dict().
--torch-checkpoint-dir writes <dir>/step_NNNNNNNNN/state.pt (+COMPLETE, latest) in the layout
inference/generate.py reads, so set training.checkpoint_dir to that dir and run generate.py as usual.
Runs on CPU; no TPU needed.
"""
import argparse
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import numpy as np  # noqa: E402
from jax.sharding import SingleDeviceSharding  # noqa: E402
from jax_training.checkpoint import Checkpointer, abstract_like  # noqa: E402
from jax_training.config import load_config  # noqa: E402
from jax_training.convert import to_torch_state_dict  # noqa: E402
from jax_training.model import init_params  # noqa: E402


def load_params(checkpoint_dir, config, step=None):
    cfg = load_config(config).model
    ckpt = Checkpointer(checkpoint_dir, read_only=True)
    step = step if step is not None else ckpt.latest_step()
    if step is None:
        raise FileNotFoundError(f"No checkpoint found in {checkpoint_dir}")
    abstract = abstract_like(jax.eval_shape(lambda k: init_params(cfg, k), jax.random.PRNGKey(0)),
                             SingleDeviceSharding(jax.devices("cpu")[0]))
    params = ckpt.restore_params(step, abstract)
    ckpt.close()
    return cfg, step, params


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/training_tpu.yaml")
    p.add_argument("--checkpoint-dir", required=True)
    p.add_argument("--step", type=int, help="default: latest")
    p.add_argument("--out", help="output .safetensors path")
    p.add_argument("--torch-checkpoint-dir", help="also write a generate.py-compatible torch checkpoint dir")
    a = p.parse_args(argv)
    if not (a.out or a.torch_checkpoint_dir):
        p.error("give --out and/or --torch-checkpoint-dir")
    cfg, step, params = load_params(a.checkpoint_dir, a.config, a.step)
    state = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in to_torch_state_dict(params).items()}
    if a.out:
        from safetensors.numpy import save_file
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        save_file(state, a.out, metadata={"format": "pt", "step": str(step)})
        print(f"wrote {a.out} ({len(state)} tensors, step {step})")
    if a.torch_checkpoint_dir:
        import torch
        dest = Path(a.torch_checkpoint_dir) / f"step_{step:09d}"
        dest.mkdir(parents=True, exist_ok=True)
        torch.save({"model": {k: torch.from_numpy(v.copy()) for k, v in state.items()}, "step": step}, dest / "state.pt")
        (dest / "COMPLETE").touch()
        (Path(a.torch_checkpoint_dir) / "latest").write_text(dest.name)
        print(f"wrote {dest}/state.pt (step {step})")
    return state


if __name__ == "__main__":
    main()
