import os
import subprocess
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp
from lieflow import jax as lf

pytestmark = pytest.mark.skipif(
    not any(d.platform == "gpu" and "NVIDIA" in d.device_kind for d in jax.devices()),
    reason="JAX CUDA unavailable",
)
X64 = jax.config.jax_enable_x64
DT = jnp.float64 if X64 else jnp.float32
TOL = 2e-9 if X64 else 3e-4


def data(n=6, m=4):
    rng = np.random.default_rng(254)
    k = jnp.r_[jnp.zeros(3), jnp.linspace(0, 1, n - 2), jnp.ones(3)]
    b = jnp.asarray(rng.normal(0, 0.12, (n, 7))).at[:, 0].add(1.2)
    d = jnp.asarray(rng.normal(0, 0.07, (n, 6)))
    return k, b, d, jnp.linspace(0.08, 0.89, m)


def audit(fn, args, *targets):
    lowered = jax.jit(fn).lower(*args)
    hlo = lowered.as_text().lower()
    assert all("lieflow_cuda_" + name in hlo for name in targets)
    assert not any(s in hlo for s in ("callback", "host_callback", "pure_callback"))
    return lowered.compile()(*args)


def compare(actual, ref, tol=TOL):
    errors = []
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(ref), strict=True):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        np.testing.assert_allclose(a, b, atol=tol, rtol=tol, equal_nan=False)
        errors.append(np.max(abs(a - b), initial=0))
    return max(errors)


@pytest.mark.parametrize(
    "fn",
    [
        lf.so3_eval_jets,
        lf.se3_eval_jets,
        lf.split_se3_eval_jets,
        lf.chronopath_se3_jets,
        lf.chronopath_split_se3_jets,
    ],
)
@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("frame", ["body", "spatial", "world"])
def test_jets(fn, side, frame):
    k, b, d, u = data()
    if fn == lf.so3_eval_jets:
        b, d = b[:, :4], d[:, 3:]
    extra = (
        dict(return_jerk=True, return_quat=True)
        if fn.__name__.startswith("chrono")
        else {}
    )

    def evaluate(b, d, u, k):
        def path(*args):
            return fn(3, k, *args, frame=frame, side=side, **extra)

        y, pull = jax.vjp(path, b, d, u)
        return y, pull(
            jax.tree.map(
                lambda a: (
                    jnp.cos(jnp.arange(a.size, dtype=a.dtype)).reshape(a.shape) * 0.13
                ),
                y,
            )
        )

    prefix = "left_jets" if side == "left" else "jets"
    targets = [prefix + "_fwd", prefix + "_vjp"]
    if "split" in fn.__name__:
        targets += ["r3_jets_fwd", "r3_jets_vjp"]
    args = (b, d, u, k)
    gpu = audit(evaluate, args, *targets)
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        ref = jax.jit(evaluate)(*jax.device_put(args, cpu))
    print(fn.__name__, side, frame, compare(gpu[0], ref[0]), compare(gpu[1], ref[1]))


@pytest.mark.parametrize(
    "fn,width,plus",
    [
        (lf.so3_exp, 3, False),
        (lf.se3_exp, 6, False),
        (lf.so3_rplus, 3, True),
        (lf.se3_rplus, 6, True),
    ],
)
def test_groups(fn, width, plus):
    _, b, x, _ = data()
    x = (
        jnp.zeros_like(x[:, :width])
        .at[:, -1]
        .set(jnp.array([0.0, 1e-12, 1e-7, np.pi, 1e308 if X64 else 1e38, 0.2]))
    )
    b = (
        b[:, : width + 1]
        .at[:2, :4]
        .multiply(
            jnp.array([[1e200], [1e-200]]) if X64 else jnp.array([[1e20], [1e-20]])
        )
    )
    args = (b[None], jnp.stack([x, x])) if plus else (x,)

    def evaluate(*xs):
        y, pull = jax.vjp(fn, *xs)
        return y, pull(jnp.ones_like(y))

    result = audit(evaluate, args, "group_fwd", "group_vjp")
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        ref = jax.jit(evaluate)(*jax.device_put(args, cpu))
    compare(result, ref)
    with pytest.raises((TypeError, NotImplementedError)):
        jax.jvp(fn, args, jax.tree.map(jnp.ones_like, args))


@pytest.mark.parametrize("split", [False, True])
def test_policy(split):
    k, b, d, u = data()
    plus = lf.split_se3_rplus if split else lf.se3_rplus
    fn = lf.chronopath_split_se3_jets if split else lf.chronopath_se3_jets

    def loss(d, b, u, k):
        y = fn(3, k, plus(b, d), s_query=u, frame="world", return_quat=True)
        return sum(jnp.sin(x * 0.04).sum() for x in y)

    args = tuple(jnp.stack([a, a]) for a in (d, b, u, k))
    _, grad = audit(
        jax.vmap(jax.value_and_grad(loss, (0, 1, 2))), args, "jets_vjp", "group_vjp"
    )
    run = jax.jit(loss)
    h = 1e-5 if X64 else 1e-3
    for i, g in enumerate(grad):
        inputs = [d, b, u, k]
        v = jnp.sin(jnp.arange(inputs[i].size, dtype=DT)).reshape(inputs[i].shape)
        inputs[i] += h * v
        a = run(*inputs)
        inputs[i] -= 2 * h * v
        fd = (a - run(*inputs)) / (2 * h)
        compare((g[0] * v).sum(), fd, 1e-7 if X64 else 2e-3)


@pytest.mark.parametrize("fn", [lf.se3_eval_jets, lf.split_se3_eval_jets])
def test_shapes(fn):
    k, b, d, u = data()
    path = jax.jit(lambda k, b, d, u: fn(3, k, b, d, u))
    for q in [u[0], u.reshape(2, 2), u[:0]]:
        assert path(k, b, None, q).rot.shape == (*q.shape, 3, 3)
    for batch in [0, 2]:
        batchify = lambda x: jnp.broadcast_to(x, (batch, *x.shape))
        z = path(k, batchify(b), batchify(d), u)
        assert z.rot.shape == (batch, u.size, 3, 3)
        compare(z, path(batchify(k), batchify(b), batchify(d), batchify(u)))
    compare(path(k, b, None, u), path(k, b, d * 0, u))
    y = path(*(x.astype(jnp.bfloat16) for x in (k, b, d, u)))
    assert y.rot.dtype == jnp.bfloat16
    compare(
        y,
        path(*(x.astype(jnp.bfloat16).astype(jnp.float32) for x in (k, b, d, u))),
        0.08,
    )
    with pytest.raises((TypeError, NotImplementedError)):
        jax.jvp(lambda x: fn(3, k, b, x, u), (d,), (d,))


def test_mjx():
    k, b, _, u = data(16, 64)
    b, u = (jnp.broadcast_to(x, (1024, *x.shape)) for x in (b, u))
    fn = lambda b, u: lf.chronopath_se3_jets(3, k, b, s_query=u)
    y = audit(jax.vmap(fn), (b, u), "jets_fwd")
    z = audit(
        jax.vmap(fn), (b.reshape(4, 256, 16, 7), u.reshape(4, 256, 64)), "jets_fwd"
    )
    compare(
        y,
        jax.tree.map(lambda x: x.reshape(1024, 64, -1), z)._replace(
            rot=z.rot.reshape(y.rot.shape)
        ),
    )
    invalid = jax.jit(fn)(b[:2], u[:2].at[1, 0].set(-1))
    assert jnp.isfinite(invalid.rot[0]).all() and jnp.isnan(invalid.rot[1]).all()


def test_torch_free_command_buffers(tmp_path):
    code = """
import sys
sys.modules['torch']=None
import jax,jax.numpy as j, numpy as np
from lieflow import jax as lf
k=j.array([0.]*4+[1.]*4)
x=j.arange(24).reshape(4,6)*.01
f=jax.jit(lambda x:lf.split_se3_eval_jets(3,k,lf.se3_exp(x),params=j.linspace(.1,.9,32)))
for _ in range(5):
    y=jax.block_until_ready(f(x))
def loss(x):
    a=lf.se3_exp(x)
    b=lf.se3_exp(-x)
    truth=lf.se3_rplus(b,.6*lf.se3_rminus(a,b))
    for _ in range(4):
        b=lf.se3_rplus(b,.2*lf.se3_rminus(a,b))
    return (lf.se3_rminus(b,truth)**2).sum()+lf.se3_log(a).sum()
run=jax.jit(jax.value_and_grad(loss))
for _ in range(5):
    z=jax.block_until_ready(run(x))
y=tuple(y)+z
assert sys.modules['torch'] is None
np.save(sys.argv[1],np.concatenate([np.ravel(a) for a in y]))
"""
    results = []
    for i, flags in enumerate(["", "CUSTOM_CALL,FUSION,CUBLAS,CUDNN"]):
        path = tmp_path / f"run{i}.npy"
        subprocess.run(
            [sys.executable, "-c", code, str(path)],
            check=True,
            env=dict(
                os.environ,
                XLA_FLAGS="--xla_gpu_enable_command_buffer=" + flags,
                XLA_PYTHON_CLIENT_PREALLOCATE="false",
            ),
        )
        results.append(np.load(path))
    compare(*results, 0)


def test_group_broadcast_empty_and_bf16():
    _, b, d, _ = data()
    for fn in (lf.se3_rplus, lf.split_se3_rplus):
        args = (jnp.stack([b, b]), d[None])
        y = jax.jit(fn)(*args)
        compare(y, jnp.stack([fn(b, d)] * 2))
        assert jax.jit(fn)(args[0][:0], d).shape == (0, 6, 7)
        low = tuple(x.astype(jnp.bfloat16) for x in args)
        result = jax.jit(fn)(*low)
        assert result.dtype == jnp.bfloat16
        compare(result, fn(*(x.astype(jnp.float32) for x in low)), 0.015)
    assert jnp.isfinite(jax.jit(lf.rot6d_to_quat)(d)).all()


@pytest.mark.parametrize("mismatch", ["width", "dtype", "shape", "count"])
@pytest.mark.parametrize("log", [False, True])
def test_invalid_ffi(mismatch, log):
    from lieflow import _jax_cuda

    _jax_cuda._register()
    shapes = [
        jax.ShapeDtypeStruct((2, 5 if mismatch == "shape" else 4 - int(log)), DT),
        jax.ShapeDtypeStruct((2,), jnp.int32),
    ]
    call = jax.ffi.ffi_call(
        "lieflow_cuda_group_log_fwd" if log else "lieflow_cuda_group_fwd", shapes
    )
    x = jnp.ones((2, 3 + int(log)), jnp.int32 if mismatch == "dtype" else DT)
    args = (x, x) if mismatch == "count" else (x,)
    with pytest.raises(jax.errors.JaxRuntimeError, match="invalid lieflow FFI"):
        jax.block_until_ready(
            call(
                *args,
                has_base=np.int32(0),
                width=np.int32(4 if mismatch == "width" else 3),
            )
        )


@pytest.mark.parametrize("fn", [lf.se3_eval_jets, lf.split_se3_eval_jets])
def test_empty_and_zero_pullback(fn):
    k, b, d, u = data()

    def loss(b, d, q):
        y = fn(3, k, b, d, q, max_order=2, side="left", frame="world")
        return y.trans.sum() + y.vel.sum()

    grad = jax.jit(jax.grad(loss, (0, 1, 2)))
    for q in (u[0], u.reshape(2, 2), u[:0]):
        result = grad(b, d * 0, q)
        assert result[-1].shape == q.shape
        if not q.size:
            compare(result, (jnp.zeros_like(b), jnp.zeros_like(d), q), 0)
        else:
            cpu = jax.devices("cpu")[0]
            with jax.default_device(cpu):
                ref = grad(*jax.device_put((b, d * 0, q), cpu))
            compare(result, ref)


@pytest.mark.parametrize(
    "name", ["so3_log", "se3_log", "so3_rminus", "se3_rminus", "split_se3_rminus"]
)
def test_log_map(name):
    from g6_flow import poses

    fn = getattr(lf, name)
    d = 4 if name.startswith("so3") else 7
    a = jnp.asarray(poses()[:, :d], dtype=DT)
    b = jnp.eye(d, dtype=DT)[0]
    args = (a,) if name.endswith("log") else (a, b)

    def evaluate(*xs):
        y, pull = jax.vjp(fn, *xs)
        return y, pull(jnp.linspace(-0.7, 1.1, y.size, dtype=y.dtype).reshape(y.shape))

    y = audit(evaluate, args, "group_log_fwd", "group_log_vjp")
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        compare(y, jax.jit(evaluate)(*jax.device_put(args, cpu)))
    with pytest.raises((TypeError, NotImplementedError)):
        jax.jvp(fn, args, jax.tree.map(jnp.ones_like, args))
    low = tuple(x.astype(jnp.bfloat16) for x in args)
    compare(jax.jit(fn)(*low), fn(*(x.astype(jnp.float32) for x in low)), 0.015)
    assert jax.jit(fn)(a[None][:0], *args[1:]).shape == (0, len(a), d - 1)
    batch = jnp.broadcast_to(a, (4, 256, *a.shape))
    for axes in [(0,)] if len(args) == 1 else [(0, None), (None, 0), (0, 0)]:
        inputs = tuple(
            jnp.broadcast_to(x, (4, 256, *x.shape)) if ax == 0 else x
            for ax, x in zip(axes, args)
        )
        nested = jax.vmap(jax.vmap(fn, axes), axes)
        compare(
            audit(nested, inputs, "group_log_fwd"),
            jnp.broadcast_to(y[0], (*batch.shape[:-1], d - 1)),
        )


@pytest.mark.parametrize("split", [False, True])
def test_flow_matching(split):
    from g6_flow import flow

    k, b, d, u = data()
    args = b, lf.se3_rplus(b, d), u, k

    def loss(b, target, u, k):
        return flow(lf, split, k, b, target, u)

    run = jax.value_and_grad(loss, (0, 1, 2))
    result = audit(run, args, "group_log_fwd", "group_log_vjp", "jets_vjp")
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        compare(result, jax.jit(run)(*jax.device_put(args, cpu)))


def test_log_scale():
    from g6_flow import poses

    a = jnp.asarray(poses()[:, :4], dtype=DT)
    grad = jax.jit(jax.grad(lambda q, weight: lf.so3_log(q).sum() * weight))
    for scale in [1e-200, 1e200] if X64 else [1e-30, 1e30]:
        compare(grad(a * scale, scale), grad(a, 1.0))


def test_ffi_contract(tmp_path):
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[2] / "crates/lieflow-cuda/tests/ffi_contract.c"
    )
    binary = tmp_path / "ffi_contract"
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Wconversion",
            "-pedantic",
            "-Werror",
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([str(binary)], check=True)
