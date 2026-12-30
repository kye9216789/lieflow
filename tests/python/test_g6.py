import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

import lieflow as lf
import lieflow.jax as lj
import lieflow.torch as lt
from g6_flow import flow, poses


@pytest.mark.parametrize("name", ["so3", "se3", "split_se3"])
def test_coordinates(name):
    width = 4 if name == "so3" else 7
    a = poses()[:, :width].copy()
    b = np.eye(width)[0]
    minus = name + "_rminus"
    fn = getattr(lt, minus)
    x, y = map(torch.from_numpy, (a, b))
    expected = getattr(lf, minus)(a, b)
    np.testing.assert_allclose(expected[:6], expected[6:], atol=1e-14)
    np.testing.assert_allclose(fn(x, y), expected, atol=1e-14)
    out = getattr(lt, name + "_rplus")(y, fn(x, y))
    torch.testing.assert_close(
        fn(out, x), torch.zeros_like(out[..., 1:]), atol=1e-13, rtol=0
    )
    if name != "split_se3":
        log = getattr(lt, name + "_log")
        np.testing.assert_allclose(log(x), getattr(lf, name + "_log")(a), atol=1e-13)
        torch.testing.assert_close(log(getattr(lt, name + "_exp")(log(x))), log(x))
        cut = x[0].clone()
        cut[:2] = torch.tensor([0.0, 1.0])
        torch.testing.assert_close(log(cut)[-3], cut.new_tensor(math.pi))
        jlog = getattr(lj, name + "_log")
        ja = jnp.asarray(a)
        val, pull = jax.vjp(jax.jit(jlog), ja)
        np.testing.assert_allclose(val, expected, atol=2e-6)
        assert jnp.isfinite(pull(jnp.ones_like(val))[0]).all()
        assert torch.autograd.gradgradcheck(log, (x[:1].requires_grad_(),))
    for args in [(x[None], y), (y, x[None])]:
        args = tuple(t.detach().requires_grad_() for t in args)
        assert torch.autograd.gradcheck(fn, args, fast_mode=True)
        _, tangent = torch.func.jvp(fn, args, tuple(torch.ones_like(t) for t in args))
        assert tangent.isfinite().all()
    batch = torch.stack([x, x])
    for target, base in ((batch, x), (x, batch)):
        assert fn(target, base).shape == (2, len(x), width - 1)
    with pytest.raises(ValueError):
        fn(x[..., :-1], y)
    assert fn(x[None][:0], x).shape == (0, len(x), width - 1)
    op = getattr(lj, minus)
    ja, jb = map(jnp.asarray, (a, b))
    tol = 2e-12 if jax.config.jax_enable_x64 else 2e-5
    np.testing.assert_allclose(
        jax.jit(jax.vmap(op, (0, None)))(ja, jb), expected, atol=tol
    )
    grad = jax.jit(jax.grad(lambda a, b: op(a, b).sum(), (0, 1)))(ja, jb)
    x, y = x.detach().requires_grad_(), y.requires_grad_()
    for g, ref in zip(grad, torch.autograd.grad(fn(x, y).sum(), (x, y))):
        np.testing.assert_allclose(g, ref, atol=tol, rtol=tol)
    assert jnp.isfinite(jax.jvp(lambda a: op(a, jb), (ja,), (ja,))[1]).all()
    assert op(ja[None][:0], ja).shape == (0, len(a), width - 1)


@pytest.mark.parametrize("scale", [1e-200, 1e200, 1e-30, 1e30])
def test_scaled(scale):
    double = abs(math.log10(scale)) > 100
    dtype = torch.double if double else torch.float
    x = torch.tensor(poses()[:5, :4], dtype=dtype)

    def grad(x, weight):
        return torch.autograd.grad(lt.so3_log(x.requires_grad_()).sum() * weight, x)[0]

    torch.testing.assert_close(grad(x * scale, scale), grad(x, 1.0))
    if not double or jax.config.jax_enable_x64:
        a = jnp.asarray(x.detach().numpy())
        f = jax.jit(jax.grad(lambda q, w: lj.so3_log(q).sum() * w))
        np.testing.assert_allclose(
            f(a * scale, scale), grad(x, 1.0), atol=2e-6, rtol=2e-6
        )


@pytest.mark.parametrize("split", [True, False])
def test_flow(split):
    k = torch.tensor([0.0] * 4 + [0.5] + [1.0] * 4, dtype=torch.double)
    b = torch.tensor(poses()[:5])
    target = lt.se3_rplus(
        b, torch.linspace(-0.12, 0.18, 30, dtype=b.dtype).reshape(5, 6)
    )
    u = torch.tensor([0.21, 0.76], dtype=b.dtype)
    args = tuple(t.requires_grad_() for t in (b, target, u))
    assert torch.autograd.gradcheck(
        lambda *xs: flow(lt, split, k, *xs), args, fast_mode=True
    )

    jk, jb, jt, ju = (jnp.asarray(t.detach().numpy()) for t in (k, *args))

    def loss(t):
        return flow(lj, split, jk, jb, t, ju)

    direction = jnp.sin(jnp.arange(jt.size, dtype=jt.dtype)).reshape(jt.shape)
    g = jax.jit(jax.grad(loss))(jt)
    h = 1e-5 if jax.config.jax_enable_x64 else 1e-3
    evaluate = jax.jit(loss)
    fd = (evaluate(jt + h * direction) - evaluate(jt - h * direction)) / (2 * h)
    tol = 1e-8 if jax.config.jax_enable_x64 else 3e-5
    np.testing.assert_allclose(jnp.sum(g * direction), fd, atol=tol, rtol=tol)


def test_high_precision():
    from g6_oracle import check_high_precision

    check_high_precision(lt, "cpu")
