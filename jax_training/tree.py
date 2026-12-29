"""Pytree naming helpers: a leaf's dotted path is its PyTorch state_dict key minus the layer/expert indices."""
import jax


def path_name(path):
    return ".".join(str(getattr(k, "key", getattr(k, "idx", k))) for k in path)


def named_leaves(tree):
    return [(path_name(p), v) for p, v in jax.tree_util.tree_flatten_with_path(tree)[0]]


def map_named(fn, tree):
    return jax.tree_util.tree_map_with_path(lambda p, v: fn(path_name(p), v), tree)


def is_norm(name):
    return name.split(".")[-2].startswith("norm")


def keep_fp32(name):
    """Leaves that stay float32 in the compute copy: embedding (fp32 residual stream), router, RMSNorm gains."""
    return name.startswith("embedding.") or ".router." in name or is_norm(name)


def no_weight_decay(name):
    """Mirrors train.py: skip decay for norms (ndim<2 in torch) and the embedding."""
    return name.startswith("embedding.") or is_norm(name)
