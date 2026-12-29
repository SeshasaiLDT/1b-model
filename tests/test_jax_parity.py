"""JAX <-> PyTorch parity, training/resume, export and sharding tests. Run on CPU: JAX_PLATFORMS=cpu pytest."""
import hashlib
import json
import os
import signal
import subprocess
import sys
import textwrap
from pathlib import Path
import numpy as np
import pytest
import yaml

jax = pytest.importorskip("jax")
torch = pytest.importorskip("torch")
import jax.numpy as jnp  # noqa: E402
import optax  # noqa: E402
from model import ModelConfig as TorchConfig, Transformer  # noqa: E402
from jax_training import fsio  # noqa: E402
from jax_training.config import ModelConfig, batch_plan, JaxOptions  # noqa: E402
from jax_training.convert import from_torch_state_dict, to_torch_state_dict  # noqa: E402
from jax_training.data import TokenStream  # noqa: E402
from jax_training.model import cast_for_compute, forward, init_params, parameter_counts  # noqa: E402
from jax_training.optim import cosine, make_optimizer  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TINY = dict(vocab_size=128, hidden_size=32, layers=2, heads=4, kv_heads=2, expert_size=64, experts=4, top_k=2,
            context=16, rope_theta=10000, balance_coef=0.01, z_coef=0.001)


def tiny_torch_model(seed=0):
    torch.manual_seed(seed)
    m = Transformer(TorchConfig(**TINY)).eval()
    with torch.no_grad():  # std .02 weights make routing nearly uniform; use a sharper random model
        for p in m.parameters():
            p.copy_(torch.randn_like(p) * 0.3 + (1.0 if p.ndim == 1 else 0.0))
    return m


def test_config_fields_match_torch():
    from dataclasses import fields
    assert [(f.name, f.default) for f in fields(ModelConfig)] == [(f.name, f.default) for f in fields(TorchConfig)]


def test_parameter_counts_match_torch():
    for kw in (TINY, {}):
        with torch.device("meta"):
            expected = Transformer(TorchConfig(**kw)).parameter_counts()
        assert parameter_counts(ModelConfig(**kw)) == expected


def test_forward_and_losses_match_torch():
    tm, cfg = tiny_torch_model(), ModelConfig(**TINY)
    ids = torch.randint(0, 128, (3, 12), generator=torch.Generator().manual_seed(1))
    tgt = torch.randint(0, 128, (3, 12), generator=torch.Generator().manual_seed(2))
    ref = tm(ids, tgt)
    params = jax.tree.map(jnp.asarray, from_torch_state_dict(tm.state_dict(), cfg))
    # capacity_factor = experts => capacity == sequence length => no token can be dropped
    out = forward(params, cfg, jnp.asarray(ids.numpy()), jnp.asarray(tgt.numpy()), dtype=jnp.float32,
                  capacity_factor=cfg.experts)
    np.testing.assert_allclose(out["logits"], ref["logits"].detach().numpy(), atol=2e-4, rtol=2e-4)
    for k in ("lm_loss", "balance", "router_z", "loss"):
        np.testing.assert_allclose(out[k], ref[k].detach().numpy(), atol=1e-5, rtol=1e-5, err_msg=k)
    np.testing.assert_allclose(out["utilization"], ref["utilization"].detach().numpy(), atol=1e-6)
    assert float(out["dropped"]) == 0.0


def test_gradients_match_torch():
    tm, cfg = tiny_torch_model(3), ModelConfig(**TINY)
    ids = torch.randint(0, 128, (2, 8), generator=torch.Generator().manual_seed(4))
    tm.zero_grad()
    tm(ids, ids)["loss"].backward()
    ref = {k: p.grad.numpy() for k, p in tm.named_parameters()}
    params = jax.tree.map(jnp.asarray, from_torch_state_dict(tm.state_dict(), cfg))
    g = jax.grad(lambda p: forward(p, cfg, jnp.asarray(ids.numpy()), jnp.asarray(ids.numpy()), dtype=jnp.float32,
                                   capacity_factor=cfg.experts)["loss"])(params)
    for k, v in to_torch_state_dict(g).items():
        np.testing.assert_allclose(v, ref[k], atol=3e-5, rtol=2e-3, err_msg=k)


def test_state_dict_roundtrip_and_keys():
    cfg = ModelConfig(**TINY)
    params = init_params(cfg, jax.random.PRNGKey(0))
    sd = to_torch_state_dict(params)
    tm = Transformer(TorchConfig(**TINY))
    assert {k: v.shape for k, v in sd.items()} == {k: tuple(v.shape) for k, v in tm.state_dict().items()}
    back = from_torch_state_dict(sd, cfg)
    assert jax.tree.all(jax.tree.map(lambda a, b: bool((np.asarray(a) == b).all()), params, back))


def test_static_shapes_no_recompile_and_capacity_drops():
    cfg, traces = ModelConfig(**TINY), []
    params = init_params(cfg, jax.random.PRNGKey(0))

    @jax.jit
    def f(p, x):
        traces.append(1)  # runs once per trace/compile
        return forward(cast_for_compute(p, jnp.bfloat16), cfg, x, x, capacity_factor=0.5, remat=True)

    outs = [f(params, jax.random.randint(jax.random.PRNGKey(i), (2, 16), 0, 128)) for i in range(3)]
    assert len(traces) == 1
    assert all(np.isfinite(o["loss"]) for o in outs)
    # force every token onto the same experts => capacity must overflow (and stay finite)
    skew = jax.tree.map(lambda x: x, params)
    r = np.zeros_like(np.asarray(skew["blocks"]["moe"]["router"]["weight"]))
    r[:, 0, :], r[:, 1, :] = 5.0, 4.0
    skew["blocks"]["moe"]["router"]["weight"] = jnp.asarray(r)
    x = jnp.abs(jax.random.normal(jax.random.PRNGKey(9), (1, 16, 32))) + 1
    del x
    out = f(skew, jnp.arange(16)[None] % 128)
    assert 0 < float(out["dropped"]) < 1 and np.isfinite(out["loss"])


def test_schedule_and_adamw_match_torch():
    t = dict(learning_rate=3e-3, min_lr=3e-4, warmup_steps=4, max_steps=20, weight_decay=0.1,
             betas=[0.9, 0.95], grad_clip=1.0)
    from training.scheduler import cosine as torch_cosine
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=t["learning_rate"])
    sched = torch_cosine(opt, t["learning_rate"], t["min_lr"], t["warmup_steps"], t["max_steps"])
    fn = cosine(t["learning_rate"], t["min_lr"], t["warmup_steps"], t["max_steps"])
    for step in range(22):
        np.testing.assert_allclose(float(fn(step)), sched.get_last_lr()[0], rtol=1e-6)
        opt.step(); sched.step()

    tm, cfg = tiny_torch_model(5), ModelConfig(**TINY)
    ids = torch.randint(0, 128, (2, 8), generator=torch.Generator().manual_seed(6))
    tm.train(); tm(ids, ids)["loss"].backward()
    start = from_torch_state_dict(tm.state_dict(), cfg)
    grads = from_torch_state_dict({k: p.grad for k, p in tm.named_parameters()}, cfg)
    decay = [p for n, p in tm.named_parameters() if not (p.ndim < 2 or n.startswith("embedding."))]
    plain = [p for n, p in tm.named_parameters() if p.ndim < 2 or n.startswith("embedding.")]
    topt = torch.optim.AdamW([{"params": decay, "weight_decay": t["weight_decay"]}, {"params": plain, "weight_decay": 0.0}],
                             lr=fn(0).item(), betas=tuple(t["betas"]))
    torch.nn.utils.clip_grad_norm_(tm.parameters(), t["grad_clip"]); topt.step()
    tx, _ = make_optimizer(t)
    params = jax.tree.map(jnp.asarray, start)
    updates, _ = tx.update(jax.tree.map(jnp.asarray, grads), tx.init(params), params)
    new = to_torch_state_dict(optax.apply_updates(params, updates))
    for k, v in tm.state_dict().items():
        np.testing.assert_allclose(new[k], v.numpy(), atol=2e-6, rtol=1e-5, err_msg=k)


def test_batch_plan_keeps_global_batch():
    t = dict(micro_batch=1, grad_accum=64, seq_len=4096)
    for n, per in ((1, 1), (4, 1), (4, 2), (8, 1)):
        p = batch_plan(t, JaxOptions(micro_batch_per_device=per), n)
        assert p.accum * p.micro_global * 4096 == p.tokens == 262_144
    with pytest.raises(ValueError):
        batch_plan(t, JaxOptions(micro_batch_per_device=3), 4)


def test_signal_handler_requests_shutdown():
    from training.signals import Shutdown
    old = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        for sig in (signal.SIGTERM, signal.SIGINT):
            s = Shutdown()
            assert not s.requested
            os.kill(os.getpid(), sig)
            assert s.requested
    finally:
        for sig, h in old.items():
            signal.signal(sig, h)


# ---------------------------------------------------------------- data

def write_shards(root, tokens_by_file, manifest):
    for name, arr in tokens_by_file.items():
        (root / name).write_bytes(np.asarray(arr, dtype="<u2").tobytes())
    (root / "manifest.json").write_text(json.dumps(manifest))


def test_token_stream_matches_torch_loader_local_and_remote(tmp_path):
    from data_pipeline.loader import TokenStream as TorchStream
    data = {f"{i}.bin": np.arange(i * 5, i * 5 + 5) for i in range(3)}
    manifest = {"train": [{"file": f, "tokens": 5} for f in data], "val": {"code": [{"file": "0.bin", "tokens": 5}]}}
    write_shards(tmp_path, data, manifest)
    import fsspec
    mem = fsspec.filesystem("memory")
    for name, arr in data.items():
        mem.pipe(f"/shards/{name}", np.asarray(arr, dtype="<u2").tobytes())
    mem.pipe("/shards/manifest.json", json.dumps(manifest).encode())
    ref = TorchStream(tmp_path / "manifest.json", "train")
    for src in (str(tmp_path / "manifest.json"), "memory://shards/manifest.json"):
        s, ref.cursor = TokenStream(src, "train"), 0
        for batch, seq in ((1, 6), (2, 3)):
            rx, ry = ref.batch(batch, seq)
            x, y = s.batch(batch, seq)
            np.testing.assert_array_equal(x, rx.numpy()); np.testing.assert_array_equal(y, ry.numpy())
        ref.cursor = 0
        with pytest.raises(EOFError):
            s.batch(1, 15)
    assert TokenStream(str(tmp_path / "manifest.json"), "val", "code").ends[-1] == 5


# ---------------------------------------------------------------- training / resume / export

SEQ, MICRO, ACCUM, STEPS = 8, 2, 2, 4
TOK_STEP = SEQ * MICRO * ACCUM


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    root = tmp_path_factory.mktemp("jaxrun")
    shards = root / "shards"
    shards.mkdir()
    rng = np.random.default_rng(0)
    target = TOK_STEP * STEPS
    train = rng.integers(0, 128, target + 1)
    files = {"train_0.bin": train[:70], "train_1.bin": train[70:]}
    manifest = {"train": [{"file": k, "tokens": len(v)} for k, v in files.items()],
                "val": {}, "mix": {"a": 0.5, "b": 0.5}}
    for d in ("a", "b"):
        files[f"val_{d}.bin"] = rng.integers(0, 128, 40)
        manifest["val"][d] = [{"file": f"val_{d}.bin", "tokens": 40}]
    tok = root / "tokenizer.json"
    tok.write_text("{}")
    manifest["tokenizer_sha256"] = hashlib.sha256(tok.read_bytes()).hexdigest()
    write_shards(shards, files, manifest)
    cfg = {"model": TINY, "jax": {"capacity_factor": 4.0, "log_every": 1},
           "training": dict(seq_len=SEQ, micro_batch=MICRO, grad_accum=ACCUM, max_steps=STEPS, learning_rate=3e-3,
                            min_lr=3e-4, warmup_steps=2, weight_decay=0.1, betas=[0.9, 0.95], grad_clip=1.0,
                            dtype="bfloat16", activation_checkpointing=True, checkpoint_every=2, eval_every=2,
                            eval_batches=2, keep_last=3, seed=7, checkpoint_dir=str(root / "ckpt")),
           "data": dict(manifest=str(shards / "manifest.json"), tokenizer=str(tok), target_train_tokens=target,
                        shard_tokens=100, mix={"a": 0.5, "b": 0.5})}
    path = root / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return {"root": root, "config": str(path), "ckpt": str(root / "ckpt")}


@pytest.fixture(scope="module")
def staged_run(workdir):
    import train_jax
    from jax_training.checkpoint import Checkpointer
    base = ["--config", workdir["config"]]
    first = train_jax.main(base + ["--stop-after-steps", "3"])  # periodic ckpt @2 + forced final ckpt @3
    ck = Checkpointer(workdir["ckpt"], read_only=True)
    mid_steps, mid_meta = ck.steps(), ck.read_meta(3)
    ck.close()
    with pytest.raises(RuntimeError, match="--resume"):  # refuses to silently clobber an existing run
        train_jax.main(base)
    second = train_jax.main(base + ["--resume"])
    ck = Checkpointer(workdir["ckpt"], read_only=True)
    out = dict(first=first, second=second, mid_steps=mid_steps, mid_meta=mid_meta, end_steps=ck.steps(),
               end_meta=ck.read_meta(STEPS))
    ck.close()
    return out


def test_train_checkpoint_resume(staged_run, capfd):
    r = staged_run
    assert r["first"] == {"step": 3, "cursor": 3 * TOK_STEP}
    assert r["mid_steps"] == [2, 3] and r["mid_meta"]["cursor"] == 3 * TOK_STEP
    assert r["second"] == {"step": STEPS, "cursor": STEPS * TOK_STEP}
    assert r["end_steps"] == [2, 3, 4]
    assert r["end_meta"]["step"] == STEPS and r["end_meta"]["cursor"] == STEPS * TOK_STEP
    assert len(r["end_meta"]["rng"]) == 2


def test_resume_is_equivalent_to_uninterrupted_run(workdir, staged_run, tmp_path):
    import train_jax
    from scripts.export_jax_to_safetensors import load_params
    ref_dir = str(tmp_path / "ref")
    train_jax.main(["--config", workdir["config"], "--checkpoint-dir", ref_dir])
    _, _, a = load_params(workdir["ckpt"], workdir["config"])
    _, _, b = load_params(ref_dir, workdir["config"])
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
        np.testing.assert_allclose(np.asarray(x), np.asarray(y), atol=1e-5, rtol=1e-4)


def test_sigterm_flushes_emergency_checkpoint(workdir, tmp_path, monkeypatch, capfd):
    import train_jax
    from jax_training import data
    from jax_training.checkpoint import Checkpointer

    class Stop:
        requested = False

    stop, calls, original = Stop(), [], data.Prefetcher.__next__

    def spy(self):
        calls.append(1)
        stop.requested = len(calls) >= 3  # "SIGTERM" arrives while step 3 is running
        return original(self)

    monkeypatch.setattr(data.Prefetcher, "__next__", spy)
    ckpt = str(tmp_path / "preempt")
    res = train_jax.run(train_jax.parse(["--config", workdir["config"], "--checkpoint-dir", ckpt]), shutdown=stop)
    assert res["step"] == 3  # the in-flight step finished, then we stopped
    ck = Checkpointer(ckpt, read_only=True)
    assert ck.latest_step() == 3 and ck.read_meta(3)["cursor"] == 3 * TOK_STEP  # 3 is not a periodic step
    ck.close()
    lines = [json.loads(l) for l in capfd.readouterr().out.splitlines() if l.startswith("{")]
    keys = {"step", "tokens", "lm_loss", "lr", "grad_norm", "tokens_per_second", "expert_utilization", "balance",
            "router_z"}
    assert any(keys <= set(l) for l in lines) and any(l.get("event") == "final_checkpoint" for l in lines)
    assert any("val_loss" in l and set(l["domains"]) == {"a", "b"} for l in lines)


def test_export_loads_into_torch_model_with_identical_outputs(workdir, staged_run, tmp_path):
    from safetensors.torch import load_file
    from scripts.export_jax_to_safetensors import load_params, main as export
    out, tdir = tmp_path / "model.safetensors", tmp_path / "torch_ckpt"
    export(["--config", workdir["config"], "--checkpoint-dir", workdir["ckpt"], "--out", str(out),
            "--torch-checkpoint-dir", str(tdir)])
    cfg, step, params = load_params(workdir["ckpt"], workdir["config"])
    assert step == STEPS
    ids = torch.randint(0, 128, (2, 12), generator=torch.Generator().manual_seed(11))
    expected = forward(params, cfg, jnp.asarray(ids.numpy()), dtype=jnp.float32, capacity_factor=cfg.experts)

    m1 = Transformer(TorchConfig(**TINY)).eval()
    m1.load_state_dict(load_file(str(out)), strict=True)
    root = tdir  # exactly what inference/generate.py does with training.checkpoint_dir
    state = torch.load(root / (root / "latest").read_text().strip() / "state.pt", map_location="cpu",
                       weights_only=False)
    m2 = Transformer(TorchConfig(**TINY)).eval()
    m2.load_state_dict(state["model"], strict=True)
    with torch.no_grad():
        for m in (m1, m2):
            np.testing.assert_allclose(m(ids)["logits"].numpy(), np.asarray(expected["logits"]), atol=2e-4, rtol=2e-4)
    assert torch.equal(m1(ids)["logits"], m2(ids)["logits"])


# ---------------------------------------------------------------- multi-device SPMD

def test_four_device_spmd_matches_single_device():
    script = textwrap.dedent("""
        import json, jax, jax.numpy as jnp, numpy as np
        from jax_training.config import ModelConfig
        from jax_training.model import init_params
        from jax_training.optim import make_optimizer
        from jax_training.step import make_mesh, make_train_step, replicated, batch_sharding
        cfg = ModelConfig(**%(tiny)r)
        t = dict(learning_rate=3e-3, min_lr=3e-4, warmup_steps=2, max_steps=10, weight_decay=0.1, betas=[0.9,0.95], grad_clip=1.0)
        opt, sched = make_optimizer(t)
        devs = jax.devices(); assert len(devs) == 4, devs
        x = np.random.default_rng(0).integers(0, 128, (8, 16)).astype(np.int32)
        res = {}
        for n in (1, 4):
            mesh = make_mesh(devs[:n]); rep = replicated(mesh)
            params = jax.jit(init_params, static_argnums=0, out_shardings=rep)(cfg, jax.random.PRNGKey(0))
            state = jax.jit(opt.init, out_shardings=rep)(params)
            step = make_train_step(cfg, mesh, opt, sched, accum=8 // n, dtype=jnp.float32, capacity_factor=4.0,
                                   remat=True, remat_policy="nothing_saveable")
            xb = jax.device_put(x.reshape(8 // n, n, 16), batch_sharding(mesh))
            params, state, m = step(params, state, xb, xb)
            res[n] = dict(loss=float(m["lm_loss"]), gn=float(m["grad_norm"]), bal=float(m["balance"]),
                          p=float(jnp.abs(params["blocks"]["attn"]["q"]["weight"]).sum()))
        print("RESULT" + json.dumps(res))
    """) % {"tiny": TINY}
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_force_host_platform_device_count=4",
           "PYTHONPATH": str(ROOT)}
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, cwd=ROOT)
    assert proc.returncode == 0, proc.stderr[-3000:]
    res = json.loads(proc.stdout.split("RESULT")[1])
    one, four = res["1"], res["4"]
    # same global batch => same loss/grad/update. balance differs by design (stats are per-device microbatch).
    for k in ("loss", "gn", "p"):
        np.testing.assert_allclose(one[k], four[k], rtol=2e-4, err_msg=k)
