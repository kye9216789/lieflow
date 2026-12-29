import jax
import jax.numpy as jnp
import numpy as np
import pytest

import lieflow
from lieflow.jax import chronopath_se3_jets, eval_se3_jets, eval_so3_jets


def _build_knots(kind: str, degree: int, num_ctrl: int) -> np.ndarray:
    if kind == "clamped":
        return lieflow.uniform_clamped_knots(degree, num_ctrl)
    if kind == "open":
        return lieflow.uniform_open_knots(degree, num_ctrl, dt=0.45, t0=-0.5)
    num_interior = num_ctrl - degree - 1
    interior = np.cumsum(np.linspace(0.17, 0.31, num_interior))
    interior = interior / (interior[-1] + 0.23)
    return np.concatenate(
        [
            np.zeros(degree + 1, dtype=np.float64),
            interior,
            np.ones(degree + 1, dtype=np.float64),
        ]
    )


def _central_fd_grad_so3(degree, knots_np, base_np, delta_np, params_np, weights):
    h = 1e-6

    def scalar_loss(d_np, u_np):
        outs = lieflow.eval_so3_jets_from_tangent(degree, knots_np, base_np, d_np, u_np, 3)
        return float(sum(np.sum(o * w) for o, w in zip(outs, weights)))

    g_delta = np.zeros_like(delta_np, dtype=np.float64)
    for idx in np.ndindex(delta_np.shape):
        dp = delta_np.copy()
        dm = delta_np.copy()
        dp[idx] += h
        dm[idx] -= h
        g_delta[idx] = (scalar_loss(dp, params_np) - scalar_loss(dm, params_np)) / (2.0 * h)

    g_params = np.zeros_like(params_np, dtype=np.float64)
    for i in range(len(params_np)):
        up = params_np.copy()
        um = params_np.copy()
        up[i] += h
        um[i] -= h
        g_params[i] = (scalar_loss(delta_np, up) - scalar_loss(delta_np, um)) / (2.0 * h)

    return g_delta, g_params


def _central_fd_grad_se3(degree, knots_np, base_np, delta_np, params_np, weights):
    h = 1e-6

    def scalar_loss(d_np, u_np):
        outs = lieflow.eval_se3_jets_from_tangent(degree, knots_np, base_np, d_np, u_np, 3)
        return float(sum(np.sum(o * w) for o, w in zip(outs, weights)))

    g_delta = np.zeros_like(delta_np, dtype=np.float64)
    for idx in np.ndindex(delta_np.shape):
        dp = delta_np.copy()
        dm = delta_np.copy()
        dp[idx] += h
        dm[idx] -= h
        g_delta[idx] = (scalar_loss(dp, params_np) - scalar_loss(dm, params_np)) / (2.0 * h)

    g_params = np.zeros_like(params_np, dtype=np.float64)
    for i in range(len(params_np)):
        up = params_np.copy()
        um = params_np.copy()
        up[i] += h
        um[i] -= h
        g_params[i] = (scalar_loss(delta_np, up) - scalar_loss(delta_np, um)) / (2.0 * h)

    return g_delta, g_params


@pytest.mark.parametrize("degree", [2, 3, 4])
@pytest.mark.parametrize("knot_kind", ["clamped", "open", "non_uniform"])
def test_jax_so3_jit_value_and_grad_vs_fd(degree, knot_kind):
    x64 = bool(jax.config.jax_enable_x64)
    expected_dtype = jnp.float64 if x64 else jnp.float32
    atol = 1e-7 if x64 else 1e-4
    rtol = 1e-6 if x64 else 1e-4

    rng = np.random.default_rng(5000 + degree * 17 + len(knot_kind))
    num_ctrl = degree + 4
    knots_np = _build_knots(knot_kind, degree, num_ctrl)
    base_np = lieflow.so3_exp(rng.uniform(-0.6, 0.6, size=(num_ctrl, 3)))
    delta_np = rng.uniform(-0.35, 0.35, size=(num_ctrl, 3))
    lo, hi = float(knots_np[degree]), float(knots_np[num_ctrl])
    params_np = np.linspace(lo + 0.08 * (hi - lo), hi - 0.08 * (hi - lo), 4, dtype=np.float64)

    weights_np = [
        rng.uniform(-1.0, 1.0, size=(4, 3, 3)),
        rng.uniform(-1.0, 1.0, size=(4, 3)),
        rng.uniform(-1.0, 1.0, size=(4, 3)),
        rng.uniform(-1.0, 1.0, size=(4, 3)),
    ]

    knots_j = jnp.asarray(knots_np, dtype=expected_dtype)
    base_j = jnp.asarray(base_np, dtype=expected_dtype)
    delta_j = jnp.asarray(delta_np, dtype=expected_dtype)
    params_j = jnp.asarray(params_np, dtype=expected_dtype)
    weights_j = [jnp.asarray(w, dtype=expected_dtype) for w in weights_np]

    def loss_fn(d, u):
        outs = eval_so3_jets(degree, knots_j, base_j, d, u, max_order=3)
        return sum(jnp.sum(o * w) for o, w in zip(outs, weights_j))

    val, (g_delta, g_params) = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1)))(
        delta_j, params_j
    )
    assert val.dtype == expected_dtype
    assert g_delta.dtype == expected_dtype
    assert g_params.dtype == expected_dtype
    assert np.all(np.isfinite(np.asarray(g_delta)))
    assert np.all(np.isfinite(np.asarray(g_params)))

    fd_delta, fd_params = _central_fd_grad_so3(
        degree, knots_np, base_np, delta_np, params_np, weights_np
    )
    np.testing.assert_allclose(np.asarray(g_delta, dtype=np.float64), fd_delta, atol=atol, rtol=rtol)
    np.testing.assert_allclose(np.asarray(g_params, dtype=np.float64), fd_params, atol=atol, rtol=rtol)


@pytest.mark.parametrize("degree", [2, 3, 4])
@pytest.mark.parametrize("knot_kind", ["clamped", "open", "non_uniform"])
def test_jax_se3_jit_value_and_grad_vs_fd(degree, knot_kind):
    x64 = bool(jax.config.jax_enable_x64)
    expected_dtype = jnp.float64 if x64 else jnp.float32
    atol = 1e-7 if x64 else 1e-4
    rtol = 1e-6 if x64 else 1e-4

    rng = np.random.default_rng(6000 + degree * 19 + len(knot_kind))
    num_ctrl = degree + 4
    knots_np = _build_knots(knot_kind, degree, num_ctrl)
    base_np = lieflow.se3_exp(rng.uniform(-0.5, 0.5, size=(num_ctrl, 6)))
    delta_np = rng.uniform(-0.3, 0.3, size=(num_ctrl, 6))
    lo, hi = float(knots_np[degree]), float(knots_np[num_ctrl])
    params_np = np.linspace(lo + 0.08 * (hi - lo), hi - 0.08 * (hi - lo), 4, dtype=np.float64)

    weights_np = [
        rng.uniform(-1.0, 1.0, size=(4, 3, 3)),
        rng.uniform(-1.0, 1.0, size=(4, 3)),
        rng.uniform(-1.0, 1.0, size=(4, 6)),
        rng.uniform(-1.0, 1.0, size=(4, 6)),
        rng.uniform(-1.0, 1.0, size=(4, 6)),
    ]

    knots_j = jnp.asarray(knots_np, dtype=expected_dtype)
    base_j = jnp.asarray(base_np, dtype=expected_dtype)
    delta_j = jnp.asarray(delta_np, dtype=expected_dtype)
    params_j = jnp.asarray(params_np, dtype=expected_dtype)
    weights_j = [jnp.asarray(w, dtype=expected_dtype) for w in weights_np]

    def loss_fn(d, u):
        outs = eval_se3_jets(degree, knots_j, base_j, d, u, max_order=3)
        return sum(jnp.sum(o * w) for o, w in zip(outs, weights_j))

    val, (g_delta, g_params) = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1)))(
        delta_j, params_j
    )
    assert val.dtype == expected_dtype
    assert g_delta.dtype == expected_dtype
    assert g_params.dtype == expected_dtype
    assert np.all(np.isfinite(np.asarray(g_delta)))
    assert np.all(np.isfinite(np.asarray(g_params)))

    fd_delta, fd_params = _central_fd_grad_se3(
        degree, knots_np, base_np, delta_np, params_np, weights_np
    )
    np.testing.assert_allclose(np.asarray(g_delta, dtype=np.float64), fd_delta, atol=atol, rtol=rtol)
    np.testing.assert_allclose(np.asarray(g_params, dtype=np.float64), fd_params, atol=atol, rtol=rtol)


def test_jax_vjp_and_chronopath_se3_jets():
    x64 = bool(jax.config.jax_enable_x64)
    expected_dtype = jnp.float64 if x64 else jnp.float32
    atol = 1e-7 if x64 else 1e-4
    rtol = 1e-6 if x64 else 1e-4

    rng = np.random.default_rng(7001)
    degree = 3
    num_ctrl = 7
    knots_np = lieflow.uniform_clamped_knots(degree, num_ctrl)
    base_np = lieflow.se3_exp(rng.uniform(-0.5, 0.5, size=(num_ctrl, 6)))
    delta_np = rng.uniform(-0.25, 0.25, size=(num_ctrl, 6))
    params_np = np.array([0.15, 0.44, 0.72, 0.89], dtype=np.float64)

    knots_j = jnp.asarray(knots_np, dtype=expected_dtype)
    base_j = jnp.asarray(base_np, dtype=expected_dtype)
    delta_j = jnp.asarray(delta_np, dtype=expected_dtype)
    params_j = jnp.asarray(params_np, dtype=expected_dtype)

    primals, vjp_fn = jax.vjp(
        lambda d, u: chronopath_se3_jets(degree, knots_j, base_j, d, u),
        delta_j,
        params_j,
    )
    rot, trans, xi_s, xi_ss = primals
    assert rot.shape == (4, 3, 3) and rot.dtype == expected_dtype
    assert trans.shape == (4, 3) and trans.dtype == expected_dtype
    assert xi_s.shape == (4, 6) and xi_s.dtype == expected_dtype
    assert xi_ss.shape == (4, 6) and xi_ss.dtype == expected_dtype

    cots_np = [
        rng.uniform(-1.0, 1.0, size=(4, 3, 3)),
        rng.uniform(-1.0, 1.0, size=(4, 3)),
        rng.uniform(-1.0, 1.0, size=(4, 6)),
        rng.uniform(-1.0, 1.0, size=(4, 6)),
    ]
    cots_j = tuple(jnp.asarray(c, dtype=expected_dtype) for c in cots_np)
    assert isinstance(primals, lieflow.ChronoPathSE3Jets)
    g_delta, g_params = vjp_fn(type(primals)(*cots_j))

    full_weights = cots_np + [np.zeros((4, 6), dtype=np.float64)]
    fd_delta, fd_params = _central_fd_grad_se3(
        degree, knots_np, base_np, delta_np, params_np, full_weights
    )
    np.testing.assert_allclose(np.asarray(g_delta, dtype=np.float64), fd_delta, atol=atol, rtol=rtol)
    np.testing.assert_allclose(np.asarray(g_params, dtype=np.float64), fd_params, atol=atol, rtol=rtol)


def test_jax_chronopath_se3_jets_scalar_and_2d_shapes():
    x64 = bool(jax.config.jax_enable_x64)
    expected_dtype = jnp.float64 if x64 else jnp.float32
    atol = 1e-7 if x64 else 1e-4
    rtol = 1e-6 if x64 else 1e-4

    rng = np.random.default_rng(7101)
    degree = 3
    num_ctrl = 7
    knots_np = lieflow.uniform_clamped_knots(degree, num_ctrl)
    base_np = lieflow.se3_exp(rng.uniform(-0.5, 0.5, size=(num_ctrl, 6)))
    delta_np = rng.uniform(-0.25, 0.25, size=(num_ctrl, 6))

    knots_j = jnp.asarray(knots_np, dtype=expected_dtype)
    base_j = jnp.asarray(base_np, dtype=expected_dtype)
    delta_j = jnp.asarray(delta_np, dtype=expected_dtype)

    u_scalar_np = np.array([0.43], dtype=np.float64)
    u_scalar_j = jnp.asarray(0.43, dtype=expected_dtype)
    sc_weights_np = [
        rng.uniform(-1.0, 1.0, size=(1, 3, 3)),
        rng.uniform(-1.0, 1.0, size=(1, 3)),
        rng.uniform(-1.0, 1.0, size=(1, 6)),
        rng.uniform(-1.0, 1.0, size=(1, 6)),
    ]
    sc_weights_j = [jnp.asarray(w[0], dtype=expected_dtype) for w in sc_weights_np]

    def loss_scalar(d, u):
        outs = chronopath_se3_jets(degree, knots_j, base_j, d, u)
        return sum(jnp.sum(o * w) for o, w in zip(outs, sc_weights_j)), outs

    (_, outs_sc), (gd_sc, gu_sc) = jax.jit(
        jax.value_and_grad(loss_scalar, argnums=(0, 1), has_aux=True)
    )(delta_j, u_scalar_j)
    for arr, shape in zip(outs_sc, [(3, 3), (3,), (6,), (6,)]):
        assert arr.shape == shape and arr.dtype == expected_dtype
    assert gu_sc.shape == () and gu_sc.dtype == expected_dtype
    fd_d_sc, fd_u_sc = _central_fd_grad_se3(
        degree, knots_np, base_np, delta_np, u_scalar_np, sc_weights_np + [np.zeros((1, 6))]
    )
    np.testing.assert_allclose(np.asarray(gd_sc, dtype=np.float64), fd_d_sc, atol=atol, rtol=rtol)
    np.testing.assert_allclose(float(gu_sc), float(fd_u_sc[0]), atol=atol, rtol=rtol)

    u_2d_np = np.array([[0.12, 0.28, 0.44], [0.59, 0.73, 0.88]], dtype=np.float64)
    u_2d_j = jnp.asarray(u_2d_np, dtype=expected_dtype)
    w_2d_flat_np = [
        rng.uniform(-1.0, 1.0, size=(6, 3, 3)),
        rng.uniform(-1.0, 1.0, size=(6, 3)),
        rng.uniform(-1.0, 1.0, size=(6, 6)),
        rng.uniform(-1.0, 1.0, size=(6, 6)),
    ]
    w_2d_j = [
        jnp.asarray(w.reshape((2, 3) + w.shape[1:]), dtype=expected_dtype) for w in w_2d_flat_np
    ]

    def loss_2d(d, u):
        outs = chronopath_se3_jets(degree, knots_j, base_j, d, u)
        return sum(jnp.sum(o * w) for o, w in zip(outs, w_2d_j)), outs

    (_, outs_2d), (gd_2d, gu_2d) = jax.jit(
        jax.value_and_grad(loss_2d, argnums=(0, 1), has_aux=True)
    )(delta_j, u_2d_j)
    for arr, shape in zip(outs_2d, [(2, 3, 3, 3), (2, 3, 3), (2, 3, 6), (2, 3, 6)]):
        assert arr.shape == shape and arr.dtype == expected_dtype
    assert gu_2d.shape == (2, 3) and gu_2d.dtype == expected_dtype
    fd_d_2d, fd_u_2d = _central_fd_grad_se3(
        degree,
        knots_np,
        base_np,
        delta_np,
        u_2d_np.reshape(-1),
        w_2d_flat_np + [np.zeros((6, 6))],
    )
    np.testing.assert_allclose(np.asarray(gd_2d, dtype=np.float64), fd_d_2d, atol=atol, rtol=rtol)
    np.testing.assert_allclose(
        np.asarray(gu_2d, dtype=np.float64), fd_u_2d.reshape((2, 3)), atol=atol, rtol=rtol
    )


def test_jax_integer_inputs_promote_to_real_float():
    x64 = bool(jax.config.jax_enable_x64)
    expected_dtype = jnp.float64 if x64 else jnp.float32
    atol = 1e-12 if x64 else 1e-5

    degree = 3
    num_ctrl = 4
    knots_np = lieflow.uniform_clamped_knots(degree, num_ctrl)
    base_so3_np = lieflow.so3_exp(
        np.array(
            [
                [0.2, -0.3, 0.25],
                [0.5, 0.1, -0.2],
                [-0.2, 0.4, 0.3],
                [0.1, -0.2, 0.6],
            ],
            dtype=np.float64,
        )
    )
    int_delta_so3 = jnp.zeros((num_ctrl, 3), dtype=jnp.int32)
    int_params = jnp.array([0], dtype=jnp.int32)

    rot_i, vel_i, acc_i, jerk_i = eval_so3_jets(
        degree, knots_np, base_so3_np, int_delta_so3, int_params, max_order=3
    )
    rot_f, vel_f, acc_f, jerk_f = eval_so3_jets(
        degree,
        knots_np,
        base_so3_np,
        jnp.zeros((num_ctrl, 3), dtype=expected_dtype),
        jnp.array([0.0], dtype=expected_dtype),
        max_order=3,
    )
    for arr in (rot_i, vel_i, acc_i, jerk_i):
        assert arr.dtype == expected_dtype
    assert abs(float(rot_i[0, 0, 0])) > 0.5
    np.testing.assert_allclose(np.asarray(rot_i), np.asarray(rot_f), atol=atol)
    np.testing.assert_allclose(np.asarray(vel_i), np.asarray(vel_f), atol=atol)
    np.testing.assert_allclose(np.asarray(acc_i), np.asarray(acc_f), atol=atol)
    np.testing.assert_allclose(np.asarray(jerk_i), np.asarray(jerk_f), atol=atol)

    base_se3_np = lieflow.se3_exp(
        np.array(
            [
                [0.3, -0.2, 0.4, 0.2, -0.3, 0.25],
                [0.6, 0.1, 0.2, 0.5, 0.1, -0.2],
                [0.9, 0.4, -0.1, -0.2, 0.4, 0.3],
                [1.2, 0.2, 0.5, 0.1, -0.2, 0.6],
            ],
            dtype=np.float64,
        )
    )
    int_delta_se3 = jnp.zeros((num_ctrl, 6), dtype=jnp.int32)
    rot_se3_i, trans_se3_i, vel_se3_i, acc_se3_i, jerk_se3_i = eval_se3_jets(
        degree, knots_np, base_se3_np, int_delta_se3, int_params, max_order=3
    )
    rot_se3_f, trans_se3_f, vel_se3_f, acc_se3_f, jerk_se3_f = eval_se3_jets(
        degree,
        knots_np,
        base_se3_np,
        jnp.zeros((num_ctrl, 6), dtype=expected_dtype),
        jnp.array([0.0], dtype=expected_dtype),
        max_order=3,
    )
    for arr in (rot_se3_i, trans_se3_i, vel_se3_i, acc_se3_i, jerk_se3_i):
        assert arr.dtype == expected_dtype
    assert abs(float(rot_se3_i[0, 0, 0])) > 0.5
    np.testing.assert_allclose(np.asarray(rot_se3_i), np.asarray(rot_se3_f), atol=atol)
    np.testing.assert_allclose(np.asarray(trans_se3_i), np.asarray(trans_se3_f), atol=atol)
    np.testing.assert_allclose(np.asarray(vel_se3_i), np.asarray(vel_se3_f), atol=atol)
    np.testing.assert_allclose(np.asarray(acc_se3_i), np.asarray(acc_se3_f), atol=atol)
    np.testing.assert_allclose(np.asarray(jerk_se3_i), np.asarray(jerk_se3_f), atol=atol)


def test_jax_mixed_narrow_float_and_int_inputs():
    x64 = bool(jax.config.jax_enable_x64)
    expected_dtype = jnp.float64 if x64 else jnp.float32
    atol = 1e-7 if x64 else 1e-4

    degree = 3
    z_angles = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.3], [0.0, 0.0, 0.6], [0.0, 0.0, 0.9]])
    base_so3 = lieflow.so3_exp(z_angles)
    se3_twists = np.column_stack(
        [
            np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.5, 0.1, 0.0], [0.9, 0.2, 0.1]]),
            z_angles,
        ]
    )
    base_se3 = lieflow.se3_exp(se3_twists)

    knots_2049 = np.array([2048.0] * 4 + [2052.0] * 4, dtype=np.float64)
    u_2049_int = jnp.array([2049], dtype=jnp.int32)
    u_2049_f64 = np.array([2049.0], dtype=np.float64)
    ref_so3_rot, _, _, _ = lieflow.eval_so3_jets_from_tangent(
        degree, knots_2049, base_so3, np.zeros((4, 3), dtype=np.float64), u_2049_f64, 3
    )
    ref_se3_rot, ref_se3_trans, _, _, _ = lieflow.eval_se3_jets_from_tangent(
        degree, knots_2049, base_se3, np.zeros((4, 6), dtype=np.float64), u_2049_f64, 3
    )

    rot_so3_f16, _, _, _ = eval_so3_jets(
        degree, knots_2049, base_so3, jnp.zeros((4, 3), dtype=jnp.float16), u_2049_int, max_order=3
    )
    assert rot_so3_f16.dtype == expected_dtype
    np.testing.assert_allclose(np.asarray(rot_so3_f16, dtype=np.float64), ref_so3_rot, atol=atol)
    assert abs(float(rot_so3_f16[0, 1, 0]) - 0.22310637) < 1e-4

    rot_se3_f16, trans_se3_f16, _, _, _ = eval_se3_jets(
        degree, knots_2049, base_se3, jnp.zeros((4, 6), dtype=jnp.float16), u_2049_int, max_order=3
    )
    assert rot_se3_f16.dtype == expected_dtype
    assert trans_se3_f16.dtype == expected_dtype
    np.testing.assert_allclose(np.asarray(rot_se3_f16, dtype=np.float64), ref_se3_rot, atol=atol)
    np.testing.assert_allclose(np.asarray(trans_se3_f16, dtype=np.float64), ref_se3_trans, atol=atol)

    rot_cp, trans_cp, _, _ = chronopath_se3_jets(
        degree, knots_2049, base_se3, jnp.zeros((4, 6), dtype=jnp.float16), u_2049_int
    )
    assert rot_cp.dtype == expected_dtype
    np.testing.assert_allclose(np.asarray(rot_cp, dtype=np.float64), ref_se3_rot, atol=atol)
    np.testing.assert_allclose(np.asarray(trans_cp, dtype=np.float64), ref_se3_trans, atol=atol)

    knots_unit = lieflow.uniform_clamped_knots(degree, 4)
    u_half_f16 = jnp.array([0.5], dtype=jnp.float16)
    int_delta_so3 = jnp.array([[0, 0, 1], [0, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=jnp.int32)
    ref_so3_rev, _, _, _ = lieflow.eval_so3_jets_from_tangent(
        degree,
        knots_unit,
        base_so3,
        np.array(int_delta_so3, dtype=np.float64),
        np.array([0.5], dtype=np.float64),
        3,
    )
    rot_so3_rev, _, _, _ = eval_so3_jets(
        degree, knots_unit, base_so3, int_delta_so3, u_half_f16, max_order=3
    )
    assert rot_so3_rev.dtype == expected_dtype
    np.testing.assert_allclose(np.asarray(rot_so3_rev, dtype=np.float64), ref_so3_rev, atol=atol)

    int_delta_se3 = jnp.array(
        [[1, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]],
        dtype=jnp.int32,
    )
    ref_se3_rev_r, ref_se3_rev_t, _, _, _ = lieflow.eval_se3_jets_from_tangent(
        degree,
        knots_unit,
        base_se3,
        np.array(int_delta_se3, dtype=np.float64),
        np.array([0.5], dtype=np.float64),
        3,
    )
    rot_se3_rev, trans_se3_rev, _, _, _ = eval_se3_jets(
        degree, knots_unit, base_se3, int_delta_se3, u_half_f16, max_order=3
    )
    assert rot_se3_rev.dtype == expected_dtype
    assert trans_se3_rev.dtype == expected_dtype
    np.testing.assert_allclose(np.asarray(rot_se3_rev, dtype=np.float64), ref_se3_rev_r, atol=atol)
    np.testing.assert_allclose(np.asarray(trans_se3_rev, dtype=np.float64), ref_se3_rev_t, atol=atol)

    if x64:
        knots_big = np.array([16777216.0] * 4 + [16777220.0] * 4, dtype=np.float64)
        u_big_int = jnp.array([16777217], dtype=jnp.int32)
        rot_so3_big, _, _, _ = eval_so3_jets(
            degree,
            knots_big,
            base_so3,
            jnp.zeros((4, 3), dtype=jnp.float32),
            u_big_int,
            max_order=3,
        )
        assert rot_so3_big.dtype == jnp.float64
        np.testing.assert_allclose(float(rot_so3_big[0, 1, 0]), 0.22310637, atol=1e-6)

        rot_se3_big, trans_se3_big, _, _, _ = eval_se3_jets(
            degree,
            knots_big,
            base_se3,
            jnp.zeros((4, 6), dtype=jnp.float32),
            u_big_int,
            max_order=3,
        )
        assert rot_se3_big.dtype == jnp.float64
        assert trans_se3_big.dtype == jnp.float64
        np.testing.assert_allclose(float(rot_se3_big[0, 1, 0]), 0.22310637, atol=1e-6)

        rot_so3_rev32, _, _, _ = eval_so3_jets(
            degree,
            knots_unit,
            base_so3,
            int_delta_so3,
            jnp.array([0.5], dtype=jnp.float32),
            max_order=3,
        )
        assert rot_so3_rev32.dtype == jnp.float64
        np.testing.assert_allclose(np.asarray(rot_so3_rev32), ref_so3_rev, atol=1e-12)

        rot_se3_rev32, trans_se3_rev32, _, _, _ = eval_se3_jets(
            degree,
            knots_unit,
            base_se3,
            int_delta_se3,
            jnp.array([0.5], dtype=jnp.float32),
            max_order=3,
        )
        assert rot_se3_rev32.dtype == jnp.float64
        np.testing.assert_allclose(np.asarray(rot_se3_rev32), ref_se3_rev_r, atol=1e-12)
        np.testing.assert_allclose(np.asarray(trans_se3_rev32), ref_se3_rev_t, atol=1e-12)
