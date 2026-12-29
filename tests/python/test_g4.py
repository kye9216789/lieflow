import numpy as np
import pytest
import torch
import lieflow as lf
import lieflow.torch as lt


@pytest.mark.parametrize(
    "cls,width", [(lf.SO3Spline, 4), (lf.SE3Spline, 7), (lf.SplitSE3Spline, 7)]
)
def test_fit_batch(cls, width):
    k = lf.uniform_clamped_knots(3, 6)
    u = np.linspace(0, 1, 12)
    x = np.random.default_rng(4090).normal(0, 0.04, (3, 12, width))
    x[..., 0] += 1
    init = x[:, ::2].copy()
    weights = np.linspace(0.5, 1.5, 36).reshape(3, 12)
    opts = dict(pin_start=1, pin_end=1, smoothness_weight=0.01)
    for w in (weights, weights[0]):
        r = cls.fit_lsq_batch(x, u, k, 3, init, w, **opts)
        assert not r.knots.flags.writeable and r.ctrl_poses.flags.c_contiguous
        for i, row in enumerate(x):
            ref = cls.fit_lsq(3, k, u, row, init[i], w[i] if w.ndim == 2 else w, **opts)
            np.testing.assert_array_equal(
                r.ctrl_poses[i].view("u8"), ref.spline.control_poses.view("u8")
            )
            for key in ("iterations", "converged", "final_cost", "grad_norm"):
                assert getattr(r, key)[i] == getattr(ref, key)
    assert cls.fit_lsq_batch(x[:0], u, k, 3).ctrl_poses.shape == (0, 6, width)
    with pytest.raises(ValueError):
        cls.fit_lsq_batch(x[:0], u, k, 3, grad_tol=-1)


@pytest.mark.parametrize("angle", [0.0, 1e-8, 0.7, np.pi])
def test_group(angle):
    x = torch.tensor(
        [0.3, -0.1, 0.2, angle, 0.0, 0.0], dtype=torch.double, requires_grad=True
    )
    b = torch.tensor(
        [1.2, 0.1, 0.2, -0.2, 0.1, 0.2, 0.3], dtype=torch.double, requires_grad=True
    )
    for fn, args in [
        (lt.so3_exp, (x[3:],)),
        (lt.se3_exp, (x,)),
        (lt.so3_rplus, (b[:4], x[3:])),
        (lt.se3_rplus, (b, x)),
        (lt.split_se3_rplus, (b, x)),
    ]:
        assert torch.autograd.gradcheck(fn, args)
    np.testing.assert_allclose(
        lt.se3_exp(x).detach(), lf.se3_exp(x.detach().numpy()), atol=1e-13
    )
    assert torch.autograd.gradcheck(lt.rot6d_to_quat, (b[1:],))


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("nonzero", [False, True])
def test_policy(split, nonzero):
    torch.manual_seed(42)
    b = torch.randn(5, 7, dtype=torch.double) * 0.03
    b[:, 0] += 1.2
    x = torch.randn(5, 6, dtype=torch.double) * 0.04
    u = torch.tensor([0.23, 0.76], dtype=torch.double)
    k = torch.tensor(lf.uniform_clamped_knots(3, 5))
    d = x.clone() if nonzero else None
    plus = lt.split_se3_rplus if split else lt.se3_rplus
    jets = lt.chronopath_split_se3_jets if split else lt.chronopath_se3_jets

    def loss(base, xi, s):
        return sum(t.sum() for t in jets(3, k, plus(base, xi), d, s_query=s))

    assert torch.autograd.gradcheck(
        loss, tuple(v.requires_grad_() for v in (b, x, u)), fast_mode=True
    )


@pytest.mark.parametrize("split", [False, True])
def test_jax_policy(split):
    import jax
    import jax.numpy as jnp
    import lieflow.jax as lj

    rng = np.random.default_rng(101)
    b = rng.normal(0, 0.02, (5, 7))
    b[:, 0] += 1.1
    x = rng.normal(0, 0.03, (5, 6))
    x[0] = 0
    k = jnp.asarray(lf.uniform_clamped_knots(3, 5))
    args = tuple(map(jnp.asarray, (b, x, [0.28, 0.71])))
    plus = lj.split_se3_rplus if split else lj.se3_rplus
    jets = lj.chronopath_split_se3_jets if split else lj.chronopath_se3_jets

    def loss(base, xi, u):
        rows = jets(3, k, plus(base, xi), xi * 0.3, s_query=u)
        return sum(jnp.sum(y) for y in rows)

    grads = jax.jit(jax.grad(loss, (0, 1, 2)))(*args)
    h = 1e-5 if jax.config.jax_enable_x64 else 0.001
    for i, g in enumerate(grads):
        direction = jnp.asarray(rng.normal(size=g.shape) * 0.1)

        def probe(t):
            values = list(args)
            values[i] = values[i] + t * direction
            return loss(*values)

        fd = (probe(h) - probe(-h)) / (2 * h)
        tol = 1e-6 if jax.config.jax_enable_x64 else 0.004
        np.testing.assert_allclose(jnp.sum(g * direction), fd, atol=tol, rtol=tol)


def test_jax_groups():
    import jax
    import jax.numpy as jnp
    import lieflow.jax as lj

    x = jnp.array([[0.2, 0.1, 0.3, a, 0.0, 0.0] for a in (0.0, 1e-8, 0.7, np.pi)])
    b = jnp.array([1.1, 0.2, -0.1, 0.3, 0.2, 0.3, 0.4])
    for fn, values in [
        (lj.se3_exp, x),
        (lj.so3_exp, x[:, 3:]),
        (lambda z: lj.so3_rplus(b[:4], z), x[:, 3:]),
        (lambda z: lj.se3_rplus(b, z), x),
        (lambda z: lj.split_se3_rplus(b, z), x),
        (lj.rot6d_to_quat, x + b[1:]),
    ]:
        grad = jax.jit(jax.vmap(jax.grad(lambda z: fn(z).sum())))(values)
        assert np.isfinite(grad).all()
