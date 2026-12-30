import multiprocessing
import pickle
import warnings

import numpy as np
import pytest

import lieflow as lf
from lieflow import _jets

SPLINES = (lf.SO3Spline, lf.SE3Spline, lf.SplitSE3Spline)


def _raise(error):
    raise error("worker failure")


def test_spawn():
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        for error in (
            lf.LieFlowError,
            lf.BasisError,
            lf.DomainError,
            lf.NumericalOverflowError,
            lf.SingularityError,
            lf.ConvergenceError,
        ):
            assert error.__module__ == "lieflow._core"
            restored = pickle.loads(pickle.dumps(error("test")))
            assert type(restored) is error and restored.args == ("test",)
            with pytest.raises(error, match="worker failure") as caught:
                pool.apply_async(_raise, (error,)).get(timeout=30)
            assert type(caught.value) is error


@pytest.mark.parametrize(
    "layout", [np.asfortranarray, lambda x: x[::-1], lambda x: x[::2]]
)
def test_views(layout):
    d = layout(np.random.default_rng(17).normal(0, 0.1, (16, 6)))
    c = layout(lf.se3_exp(np.arange(96, dtype=float).reshape(16, 6) / 100))
    q = c[:, :4]
    for fn, args in [
        (lf.so3_exp, (d[:, 3:],)),
        (lf.se3_exp, (d,)),
        (lf.so3_log, (q,)),
        (lf.se3_log, (c,)),
        (lf.so3_to_matrix, (q,)),
        (lf.se3_to_matrix, (c,)),
        (lf.so3_from_matrix, (layout(lf.so3_to_matrix(q)),)),
        (lf.so3_rplus, (q, d[:, 3:])),
        (lf.se3_rplus, (c, d)),
        (lf.split_se3_rplus, (c, d)),
        (lf.so3_rminus, (q, q[::-1])),
        (lf.se3_rminus, (c, c[::-1])),
        (lf.split_se3_rminus, (c, c[::-1])),
    ]:
        np.testing.assert_array_equal(fn(*args), fn(*map(np.ascontiguousarray, args)))


@pytest.mark.parametrize("cls", SPLINES)
def test_frames(cls):
    c = lf.se3_exp(np.random.default_rng(8).normal(0, 0.3, (16, 6)))[::2]
    s = cls.uniform_clamped(3, c[:, :4] if cls is lf.SO3Spline else c)
    u = np.linspace(0, 1, 29)[::-2]
    for a, b in zip(s.pose_jacobian_csr(u), s.pose_jacobian_csr(u.copy()), strict=True):
        np.testing.assert_array_equal(a, b)
    for order in range(4):
        body = s.eval_jets(u, order)
        for frame in ("spatial", "world"):
            ref = _jets.transform(body[1:], order, frame, np.cross, np.concatenate)
            out = s.eval_jets(u, order, frame=frame)
            for a, b in zip(out[1:], ref, strict=True):
                np.testing.assert_allclose(a, b, atol=2e-11, rtol=2e-13)
            np.testing.assert_array_equal(
                s.eval_jet(u[0], order, frame=frame).vel, out.vel[0]
            )
    with pytest.raises(ValueError):
        s.eval_jets([], frame="bad")


@pytest.mark.parametrize("cls", SPLINES)
@pytest.mark.parametrize("start,end", [(1, 0), (0, 1), (1, 1), (2, 0), (0, 2)])
def test_pins(cls, start, end):
    u = np.linspace(0, 1, 29)[::2]
    k = lf.uniform_clamped_knots(3, 6)
    c = lf.se3_exp(u[:, None] * np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]))
    c[:, :4] *= 1.0000000000000002
    c[:, 2] = -0.0
    x = np.asfortranarray(c[:, :4] if cls is lf.SO3Spline else c)
    batch = np.stack([x, x[::-1]])[::-1]
    pins = dict(pin_start=start, pin_end=end)
    if max(start, end) > 1:
        for fn, args in [
            (cls.fit_lsq, (3, k, u, x)),
            (cls.fit_lsq_batch, (batch, u, k, 3)),
        ]:
            with pytest.raises(lf.DomainError, match="requires explicit initial_ctrl"):
                fn(*args, **pins)
        return
    fit = cls.fit_lsq(3, k, u, x, **pins)
    fits = cls.fit_lsq_batch(batch, u, k, 3, **pins)
    assert fit.converged and fits.converged.all()
    for ctrl, target in [(fit.spline.control_poses, x), (fits.ctrl_poses, batch)]:
        for i, pinned in [(0, start), (-1, end)]:
            if pinned:
                assert ctrl[..., i, :].tobytes() == target[..., i, :].tobytes()


def test_overflow():
    a = np.array([1.0, 0.0, 0.0, 0.0, 1e308, 0.0, 0.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for fn in (lf.se3_rminus, lf.split_se3_rminus):
            with pytest.raises(lf.NumericalOverflowError):
                fn(a, -a)


@pytest.mark.parametrize("group,width", [("so3", 3), ("se3", 6)])
def test_tangent_views(group, width):
    k = lf.uniform_clamped_knots(3, 6)
    d = np.arange(12 * width, dtype=float).reshape(12, width)[::2] / 100
    c = getattr(lf, group + "_exp")(d)[::-1]
    u = np.linspace(0.1, 0.9, 13)[::2]
    for prefix, extra in [
        ("eval", ()),
        ("jvp", (d, u)),
        ("vjp", (np.ones((14, 3, 3))[::2],)),
    ]:
        fn = getattr(lf, f"{prefix}_{group}_jets_from_tangent")
        args = (3, k, c, d, u, 2, *extra)
        ref = fn(*(x.copy() if isinstance(x, np.ndarray) else x for x in args))
        for a, b in zip(fn(*args), ref, strict=True):
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    "name", ["se3_eval_jets", "chronopath_se3_jets", "chronopath_split_se3_jets"]
)
def test_knot_side(name):
    import jax
    import jax.numpy as jnp
    import torch
    import lieflow.jax as lj
    import lieflow.torch as lt

    k = np.array([0.0, 0.0, 0.5, 1.0, 1.0])
    b = np.zeros((3, 7))
    b[:, 0] = 1.0
    b[:, 4] = [0.0, 1.0, 4.0]
    u = np.array([0.5])
    d = np.zeros((3, 6))
    t = getattr(lt, name)
    j = getattr(lj, name)
    tk, tb, td, tu = map(torch.from_numpy, (k, b, d, u))
    for side, expected in [("left", 2.0), ("right", 6.0)]:

        def velocity(delta):
            return t(1, tk, tb, delta, tu, side=side)[2][0, 0]

        def jvelocity(delta):
            return j(1, k, b, delta, u, side=side)[2][0, 0]

        direction = torch.zeros_like(td)
        direction[1, 0] = 1.0
        value, tangent = torch.func.jvp(velocity, (td,), (direction,))
        assert value.item() == expected
        assert tangent.item() == (2.0 if side == "left" else -2.0)
        assert torch.autograd.gradcheck(velocity, (td.clone().requires_grad_(),))
        values, grads = jax.vmap(jax.value_and_grad(jvelocity))(jnp.stack([d, d]))
        np.testing.assert_allclose(values, expected)
        np.testing.assert_allclose(grads[:, 1, 0], tangent.item())


@pytest.mark.parametrize("cls", SPLINES)
def test_explicit_pins(cls):
    x = lf.se3_exp(np.random.default_rng(14).normal(0, 0.1, (12, 6)))[::2]
    x[:, :4] *= 1.0000000000000002
    if cls is lf.SO3Spline:
        x = x[:, :4]
    s = cls.uniform_clamped(3, x)
    u = np.linspace(0.0, 1.0, 27)[::2]
    y = s.eval(u)
    opts = dict(pin_start=2, pin_end=2)
    fit = cls.fit_lsq(3, s.knots, u, y, initial_ctrl=x, **opts)
    batch = cls.fit_lsq_batch(y[None], u, s.knots, 3, initial_ctrl=x[None], **opts)
    for ctrl in (fit.spline.control_poses, batch.ctrl_poses[0]):
        for rows in (slice(2), slice(-2, None)):
            assert ctrl[rows].tobytes() == x[rows].tobytes()


def test_world_translation_does_not_require_representable_body_velocity():
    c = np.zeros((2, 7))
    c[:, :4] = lf.so3_exp(np.array([0.0, 0.0, np.pi / 4]))
    c[1, 4:6] = 1.4e308
    s = lf.SplitSE3Spline.uniform_clamped(1, c)
    with pytest.raises(lf.NumericalOverflowError):
        s.eval_jet(0.5, 1, frame="body")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        world = s.eval_jet(0.5, 1, frame="world")
    np.testing.assert_array_equal(world.vel[:3], c[1, 4:])


@pytest.mark.parametrize("dtype", [object, np.int64, np.complex128])
def test_invalid_view_dtype(dtype):
    with pytest.raises(TypeError):
        lf.so3_exp(np.ones((4, 3), dtype=dtype)[::-1])
