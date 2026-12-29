import os

# Must run before anything imports jax: keep tests on CPU, whatever accelerator the machine has.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
