import numpy as np
import pytest
import lieflow as lf


def case():
    rng = np.random.default_rng(4090)
    ctrl = lf.se3_exp(rng.normal(size=(7, 6)) * 0.2)
    return lf.uniform_clamped_knots(4, 7, -1.0, 2.0), ctrl, np.array([-0.51, 0.38, 1.6])


def test_knots_and_fit():
    k, b, u = case()
    np.testing.assert_array_equal(k, [-1] * 5 + [0, 1] + [2] * 5)
    assert lf.__version__
    for args in [
        (3, 7, 1.0, np.nextafter(1.0, 2.0)),
        (3, 2),
        (1, 2**62),
        (3, 6, 0.0, np.inf),
    ]:
        with pytest.raises(ValueError):
            lf.uniform_clamped_knots(*args)
    s = lf.SplitSE3Spline(4, k, b)
    assert not s.knots.flags.writeable
    t = np.linspace(-1.0, 2.0, 41)
    initial = b.copy()
    initial[1:-1, 4:] += 0.11
    fit = s.fit_lsq(4, k, t, s.eval(t), initial, pin_start=1, pin_end=1)
    np.testing.assert_allclose(fit.spline.eval(t), s.eval(t), atol=1e-12)
    np.testing.assert_array_equal(
        fit.spline.control_poses[[0, -1]].view(np.uint64), b[[0, -1]].view(np.uint64)
    )
    with pytest.raises(ValueError):
        s.eval_jets(u, frame="invalid")


@pytest.mark.parametrize("frame", ["body", "world", "spatial"])
@pytest.mark.parametrize("kind", [lf.SE3Spline, lf.SplitSE3Spline])
def test_frame_fd(frame, kind):
    k, b, u = case()
    s = kind(4, k, b)
    h = 2e-6
    x = s.eval_jets(u, frame=frame)
    y = s.eval_jets(u + h, frame=frame)
    z = s.eval_jets(u - h, frame=frame)
    r = x.rot
    dr = (y.rot - z.rot) / (2 * h)
    v = (y.trans - z.trans) / (2 * h)
    rt = r.swapaxes(-1, -2)
    w = rt @ dr if frame == "body" else dr @ rt
    omega = w[:, [2, 0, 1], [1, 2, 0]]
    if frame == "body":
        v = (rt @ v[..., None])[..., 0]
    elif frame == "spatial":
        v -= np.cross(omega, x.trans)
    np.testing.assert_allclose(x.vel, np.concatenate((v, omega), -1), atol=2e-9)
    for i in (4, 5):
        np.testing.assert_allclose(x[i], (y[i - 1] - z[i - 1]) / (2 * h), atol=2e-9)
    for order in range(4):
        out = s.eval_jets(u, order, frame=frame)
        assert len(out) == 6
        for t in out[3 + order :]:
            assert not t.any()


@pytest.mark.parametrize("frame", ["body", "world", "spatial"])
def test_torch_split(frame):
    import torch
    import lieflow.torch as lt

    k, b, u = case()
    ref = lf.SplitSE3Spline(4, k, b).eval_jets(u, frame=frame)
    k, b, u = map(torch.from_numpy, (k, b, u))
    d = torch.zeros((7, 6), dtype=torch.float64, requires_grad=True)

    def fn(x, t):
        return lt.chronopath_split_se3_jets(
            4, k, b, x, t, frame=frame, return_jerk=True, return_quat=True
        )

    out = fn(d, u)
    assert isinstance(out, lf.ChronoPathSE3JetsFull)
    for a, e in zip(out[:5], ref[1:]):
        np.testing.assert_allclose(a.detach(), e, atol=1e-12)
    assert torch.autograd.gradcheck(fn, (d, u.requires_grad_()), fast_mode=True)
    _, dy = torch.func.jvp(fn, (d, u), (torch.zeros_like(d), torch.ones_like(u)))
    torch.testing.assert_close(dy.xi_s, out.xi_ss)


def test_jax_split():
    import jax
    import jax.numpy as jnp
    import lieflow.jax as lj

    k, b, u = case()
    k, b, u = map(jnp.asarray, (k, b, u))
    d = jnp.zeros((7, 6), dtype=b.dtype)

    def fn(x, t):
        return lj.chronopath_split_se3_jets(
            4, k, b, x, t, frame="world", return_jerk=True, return_quat=True
        )

    out = jax.jit(jax.vmap(fn, in_axes=(None, 0)))(d, u)
    assert isinstance(out, lf.ChronoPathSE3JetsFull)
    g = jax.grad(lambda t: fn(d, t).trans.sum())(u)
    np.testing.assert_allclose(g, out.xi_s[..., :3].sum(-1), atol=3e-6)


def test_split_sides_and_csr():
    import torch
    import lieflow.torch as lt
    import lieflow.jax as lj
    import jax.numpy as jnp

    k = np.array([0.0] * 3 + [0.5] * 3 + [1.0] * 3)
    b = case()[1][:6]
    d = np.zeros((6, 6))
    u = np.array([0.5])
    s = lf.SplitSE3Spline(2, k, b)
    data, indices, ptr, rows, cols = s.pose_jacobian_csr(u)
    assert (rows, cols) == (6, 36)
    assert ptr[-1] == len(data) == len(indices)
    for side, index in (("left", 2), ("right", 3)):
        result = lt.split_se3_eval_jets(
            2, *map(torch.from_numpy, (k, b, d, u)), side=side
        )
        other = lj.split_se3_eval_jets(2, *map(jnp.asarray, (k, b, d, u)), side=side)
        np.testing.assert_allclose(result.trans[0], b[index, 4:], atol=1e-14)
        np.testing.assert_allclose(
            result.rot[0], lf.so3_to_matrix(b[index, :4]), atol=1e-14
        )
        for x, y in zip(result, other):
            np.testing.assert_allclose(x, y, atol=2e-5, rtol=2e-5)


def test_jax_mixed_split():
    import jax
    import jax.numpy as jnp
    import lieflow.jax as lj

    k, b, u = case()
    wide = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    narrow = jnp.float32 if jax.config.jax_enable_x64 else jnp.float16
    for dt, ut in ((wide, narrow), (narrow, wide)):
        d = jnp.zeros((7, 6), dtype=dt)
        t = jnp.asarray(u, dtype=ut)

        def loss(x, q):
            return lj.split_se3_eval_jets(4, k, b, x, q, frame="spatial").acc.sum()

        gd, gu = jax.jit(jax.grad(loss, (0, 1)))(d, t)
        assert gd.dtype == dt and gu.dtype == ut
        assert jnp.isfinite(gd).all() and jnp.isfinite(gu).all()
