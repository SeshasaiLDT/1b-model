"""Orbax checkpointing (async, local or gs://). Layout: <root>/step_000000500/{params,opt_state,meta}.
`params` is its own item so export/inference can restore weights without touching optimizer state."""
import jax
import orbax.checkpoint as ocp
from . import fsio


def abstract_like(tree, sharding):
    return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sharding), tree)


class Checkpointer:
    def __init__(self, root, keep_last=3, keep_period=10000, asynchronous=True, read_only=False):
        options = ocp.CheckpointManagerOptions(
            max_to_keep=None if read_only else keep_last, keep_period=keep_period or None, step_prefix="step",
            step_format_fixed_length=9, enable_async_checkpointing=asynchronous and not read_only,
            create=not read_only, read_only=read_only)
        self.mgr = ocp.CheckpointManager(fsio.absolute(root), options=options)

    def latest_step(self):
        return self.mgr.latest_step()

    def steps(self):
        return sorted(self.mgr.all_steps())

    def save(self, step, params, opt_state, meta, force=False):
        """Returns False if `step` is already saved. Async saves snapshot device->host before returning."""
        if step in self.mgr.all_steps():
            return False
        return self.mgr.save(step, force=force, args=ocp.args.Composite(
            params=ocp.args.StandardSave(params), opt_state=ocp.args.StandardSave(opt_state),
            meta=ocp.args.JsonSave(meta)))

    def wait(self):
        self.mgr.wait_until_finished()

    def close(self):
        self.mgr.wait_until_finished()
        self.mgr.close()

    def restore(self, step, abstract_params, abstract_opt_state):
        r = self.mgr.restore(step, args=ocp.args.Composite(
            params=ocp.args.StandardRestore(abstract_params), opt_state=ocp.args.StandardRestore(abstract_opt_state),
            meta=ocp.args.JsonRestore()))
        return r.params, r.opt_state, r.meta

    def restore_params(self, step, abstract_params):
        r = self.mgr.restore(step, args=ocp.args.Composite(params=ocp.args.StandardRestore(abstract_params)))
        return r.params

    def read_meta(self, step):
        return self.mgr.restore(step, args=ocp.args.Composite(meta=ocp.args.JsonRestore())).meta
