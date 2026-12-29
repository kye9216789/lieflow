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


@pytest.mark.parametrize("angle", [0.0, 1e-8, 1e-7, 0.7, np.pi])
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


def extreme_twists(dtype):
    angles = [0.0, 1e-12, 1e-7, 0.7, np.pi, 1e8, 1e20, 1e38]
    if dtype == np.float64:
        angles.extend([1e55, 1e155, 1e200, 1e308])
    x = np.zeros((len(angles), 6), dtype=dtype)
    x[:, :3] = [0.2, -0.1, 0.3]
    x[:, 3] = angles
    return x


def check_extreme_twists(x, y, grad, radial):
    t = x[:, 3].astype(np.float64)
    tol = 3e-6 if x.dtype == np.float32 else 2e-14
    assert np.isfinite(y).all() and np.isfinite(grad).all()
    np.testing.assert_allclose(np.linalg.norm(y[:, :4], axis=-1), 1, atol=tol, rtol=0)
    np.testing.assert_allclose(y[:, 0], np.cos(t / 2), atol=tol, rtol=0)
    np.testing.assert_allclose(y[:, 1], np.sin(t / 2), atol=tol, rtol=0)
    np.testing.assert_allclose(radial[:, 3], -0.5 * np.sin(t / 2), atol=tol, rtol=0)
    reference = np.stack([lf.se3_exp(row.astype(np.float64)) for row in x])
    np.testing.assert_allclose(y[:, 4:], reference[:, 4:], atol=tol, rtol=0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_torch_extreme_twists(dtype):
    x = extreme_twists(dtype)
    a = torch.from_numpy(x).requires_grad_()
    y = lt.se3_exp(a)
    grad = torch.autograd.grad(y.sum(), a)[0]
    radial = torch.autograd.grad(lt.so3_exp(a[:, 3:])[:, 0].sum(), a)[0]
    check_extreme_twists(x, y.detach().numpy(), grad.numpy(), radial.numpy())


def test_jax_extreme_twists():
    import jax
    import jax.numpy as jnp
    import lieflow.jax as lj

    x = extreme_twists(np.float64 if jax.config.jax_enable_x64 else np.float32)
    a = jnp.asarray(x)
    y = jax.jit(lj.se3_exp)(a)
    grad = jax.jit(jax.grad(lambda z: lj.se3_exp(z).sum()))(a)
    radial = jax.jit(jax.grad(lambda z: lj.so3_exp(z[:, 3:])[:, 0].sum()))(a)
    check_extreme_twists(x, np.asarray(y), np.asarray(grad), np.asarray(radial))


def scaled_quats(dtype):
    scales = np.array(
        [1e-200, 1.0, 1e200] if dtype == np.float64 else [1e-30, 1.0, 1e30], dtype=dtype
    )
    return scales, scales[:, None] * np.array([1.0, 0.25, -0.5, 0.125], dtype=dtype)


def check_scaled_quats(scales, q, grad):
    tol = 2e-6 if q.dtype == np.float32 else 1e-14
    assert np.isfinite(grad).all()
    np.testing.assert_allclose(np.linalg.norm(q, axis=-1), 1, atol=tol, rtol=0)
    assert np.linalg.norm(grad[1]) > 0
    np.testing.assert_allclose(
        grad * scales[:, None], np.broadcast_to(grad[1], grad.shape), rtol=tol, atol=tol
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_torch_scaled_quats(dtype):
    from lieflow import _groups

    scales, raw = scaled_quats(dtype)
    b = torch.from_numpy(raw).requires_grad_()
    q = lt.so3_rplus(b, b.new_zeros(3))
    _, d = _groups.local_coordinates(torch, b, torch.detach)
    for value in (q, d):
        grad = torch.autograd.grad(value.sum(), b)[0]
        check_scaled_quats(scales, q.detach().numpy(), grad.numpy())


def test_jax_scaled_quats():
    import jax
    import jax.numpy as jnp
    import lieflow.jax as lj
    from lieflow import _groups

    scales, raw = scaled_quats(np.float64 if jax.config.jax_enable_x64 else np.float32)
    b = jnp.asarray(raw)

    def plus(x):
        return lj.so3_rplus(x, jnp.zeros(3, dtype=x.dtype))

    def local(x):
        return _groups.local_coordinates(jnp, x, jax.lax.stop_gradient)[1]

    for fn in (plus, local):
        grad = jax.jit(jax.grad(lambda z: fn(z).sum()))(b)
        check_scaled_quats(scales, np.asarray(plus(b)), np.asarray(grad))


def weighted_rotations(dtype, width):
    twists = extreme_twists(dtype)
    twists[:, [3, 5]] = twists[:, [5, 3]]
    rows = np.vstack(
        (
            twists,
            np.array(
                [[0.2, -0.1, 0.3, 1.0, 1.0, 0.0], [0.2, -0.1, 0.3, 0.3, -0.5, 0.7]],
                dtype=dtype,
            ),
        )
    )
    seed = 4.0 if dtype == np.float64 else 16.0
    w = rows[:, 3:].astype(np.float64)
    t = np.hypot.reduce(w, axis=-1, keepdims=True)
    axis = w / np.where(t == 0, 1, t)
    expected = np.zeros_like(rows, dtype=np.float64)
    expected[:, 3:] = -0.5 * seed * np.sin(t / 2) * axis
    return rows[:, -width:].copy(), seed, expected[:, -width:]


def check_weighted_ad(expected, grad, tangent, dtype):
    tol = 3e-6 if dtype == np.float32 else 2e-14
    np.testing.assert_allclose(grad, expected, rtol=tol, atol=tol)
    np.testing.assert_allclose(tangent, expected.sum(-1), rtol=tol, atol=tol)


@pytest.mark.parametrize("width", [3, 6])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_torch_weighted_exp(width, dtype):
    values, seed, expected = weighted_rotations(dtype, width)
    x = torch.from_numpy(values).requires_grad_()
    exp = lt.so3_exp if width == 3 else lt.se3_exp

    def loss(z):
        return seed * exp(z)[..., 0]

    grad = torch.autograd.grad(loss(x).sum(), x)[0]
    _, tangent = torch.func.jvp(loss, (x,), (torch.ones_like(x),))
    check_weighted_ad(expected, grad.numpy(), tangent.detach().numpy(), dtype)


def jax_weighted_derivatives(loss, x):
    import jax
    import jax.numpy as jnp

    def derivatives(z):
        return jax.grad(loss)(z), jax.jvp(loss, (z,), (jnp.ones_like(z),))[1]

    batched = jax.vmap(derivatives)
    for fn in (batched, jax.jit(batched)):
        grad, tangent = fn(jnp.asarray(x))
        yield np.asarray(grad), np.asarray(tangent)


@pytest.mark.parametrize("width", [3, 6])
def test_jax_weighted_exp(width):
    import jax
    import lieflow.jax as lj

    dtype = np.float64 if jax.config.jax_enable_x64 else np.float32
    values, seed, expected = weighted_rotations(dtype, width)
    exp = lj.so3_exp if width == 3 else lj.se3_exp

    def loss(z):
        return seed * exp(z)[0]

    for grad, tangent in jax_weighted_derivatives(loss, values):
        check_weighted_ad(expected, grad, tangent, dtype)


@pytest.mark.parametrize("angle", [0.0, 1e-12, 1e-7, 0.7, np.pi])
def test_weighted_gradcheck(angle):
    for width, exp in ((3, lt.so3_exp), (6, lt.se3_exp)):
        x = torch.zeros((2, width), dtype=torch.double)
        x[0, -1] = angle
        x[1, -3:] = torch.tensor([1.0, 1.0, 0.0])
        x.requires_grad_()
        assert torch.autograd.gradcheck(
            lambda z: 4 * exp(z), (x,), check_forward_ad=True
        )
        assert torch.autograd.gradgradcheck(lambda z: 4 * exp(z), (x,))


@pytest.mark.parametrize("width", [3, 6])
def test_torch_weighted_base(width):
    scales, raw = scaled_quats(np.float64)
    b = torch.from_numpy(raw).requires_grad_()

    def loss(q):
        if width == 3:
            out = lt.so3_rplus(q, q.new_zeros(3))
        else:
            out = lt.se3_rplus(torch.cat((q, q.new_zeros((3, 3))), -1), q.new_zeros(6))
        return 16 * out[:, 0]

    grad = torch.autograd.grad(loss(b).sum(), b)[0]
    _, tangent = torch.func.jvp(loss, (b,), (torch.ones_like(b),))
    check_weighted_base(scales, raw, grad.numpy(), tangent.detach().numpy())


def check_weighted_base(scales, raw, grad, tangent):
    q = raw[1].astype(np.float64)
    n = np.linalg.norm(q)
    expected = 16 * (np.eye(4)[0] - q * q[0] / n**2) / n
    tol = 3e-6 if raw.dtype == np.float32 else 2e-14
    np.testing.assert_allclose(
        grad * scales[:, None],
        np.broadcast_to(expected, grad.shape),
        rtol=tol,
        atol=tol,
    )
    np.testing.assert_allclose(tangent * scales, expected.sum(), rtol=tol, atol=tol)


@pytest.mark.parametrize("width", [3, 6])
def test_jax_weighted_base(width):
    import jax
    import jax.numpy as jnp
    import lieflow.jax as lj

    scales, raw = scaled_quats(np.float64 if jax.config.jax_enable_x64 else np.float32)

    def loss(q):
        if width == 3:
            out = lj.so3_rplus(q, jnp.zeros(3, dtype=q.dtype))
        else:
            out = lj.se3_rplus(jnp.pad(q, (0, 3)), jnp.zeros(6, dtype=q.dtype))
        return 16 * out[0]

    for grad, tangent in jax_weighted_derivatives(loss, raw):
        check_weighted_base(scales, raw, grad, tangent)
