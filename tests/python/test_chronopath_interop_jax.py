from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

import chronopath as cp
from chronopath import clock
import chronopath.jax as cp_jax
from chronopath.kinematics import joint_parameters, rest_to_rest
import lieflow
from lieflow.jax import chronopath_se3_jets

DEGREE = 3
NUM_CTRL = 8
NUM_GRID = 32
MU = 0.004
ALPHA = 0.7
BETA = 0.9
GAMMA = 0.05


def _build_scene() -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    knots = lieflow.uniform_clamped_knots(DEGREE, NUM_CTRL)
    tau = np.linspace(0.0, 1.0, NUM_CTRL, dtype=np.float64)
    trans = np.column_stack(
        [
            1.4 * tau,
            0.55 * np.sin(1.6 * np.pi * tau),
            0.35 * (1.0 - np.cos(1.3 * np.pi * tau)),
        ]
    )
    rot_vec = np.column_stack(
        [
            0.45 * np.sin(1.2 * np.pi * tau) + 0.15 * tau,
            -0.35 * np.cos(1.1 * np.pi * tau) + 0.35,
            0.65 * tau - 0.25 * np.sin(2.0 * np.pi * tau),
        ]
    )
    base_ctrl_qt = lieflow.se3_exp(np.column_stack([trans, rot_vec]))
    rng = np.random.default_rng(20260401)
    delta_ctrl = rng.uniform(-0.11, 0.11, size=(NUM_CTRL, 6)).astype(np.float64)
    grid_nodes = np.linspace(0.0, 1.0, NUM_GRID, dtype=np.float64)
    v_max = np.array([1.2, 1.05, 0.95, 1.4, 1.25, 1.1], dtype=np.float64)
    a_max = np.array([3.5, 3.1, 2.8, 4.2, 3.8, 3.4], dtype=np.float64)
    return knots, base_ctrl_qt, delta_ctrl, grid_nodes, v_max, a_max


def _active_jax_spec(grid_nodes: np.ndarray) -> tuple[cp.Problem, jnp.dtype, bool]:
    x64 = bool(jax.config.jax_enable_x64)
    if x64:
        return rest_to_rest(grid_nodes, 6, backend="cpu", mu=MU), jnp.float64, False
    if cp.has_metal():
        return rest_to_rest(grid_nodes, 6, backend="metal", mu=MU), jnp.float32, False
    return rest_to_rest(grid_nodes, 6, backend="cpu", mu=MU, quadratic=True), jnp.float32, True


def _pack_params_jax(
    xi_s: jax.Array,
    xi_ss: jax.Array,
    v_max: jax.Array,
    a_max: jax.Array,
    append_min_time_cost: bool,
) -> jax.Array:
    params = joint_parameters(xi_s, xi_ss, v_max, a_max, xp=jnp)
    if not append_min_time_cost:
        return params
    stages = int(xi_s.shape[0]) - 1
    cost_tail = jnp.concatenate(
        [
            jnp.ones((1,), dtype=params.dtype),
            jnp.zeros((5 * stages,), dtype=params.dtype),
        ]
    )
    return jnp.concatenate([params, cost_tail], axis=-1)


def _select_smooth_query_times(
    cpu_spec: cp.Problem,
    knots: np.ndarray,
    base_ctrl_qt: np.ndarray,
    delta_ctrl: np.ndarray,
    grid_nodes: np.ndarray,
    v_max: np.ndarray,
    a_max: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _, _, xi_s, xi_ss, _ = lieflow.eval_se3_jets_from_tangent(
        DEGREE, knots, base_ctrl_qt, delta_ctrl, grid_nodes, 2
    )
    params = joint_parameters(xi_s, xi_ss, v_max, a_max, xp=np)
    profile = cpu_spec.solve(params).require()
    total_time = float(profile[-1])
    interior_knots = knots[DEGREE + 1 : NUM_CTRL]
    candidates = np.array([0.23, 0.49, 0.74], dtype=np.float64) * total_time
    clk = clock.evaluate(grid_nodes, profile, candidates)
    prefix = np.asarray(clk.prefix, dtype=np.float64)
    t_query = np.empty_like(candidates)
    for idx, t_cand in enumerate(candidates):
        t_val = float(t_cand)
        for shift in (0.0, 0.008, -0.008, 0.017, -0.017, 0.029, -0.029):
            t_try = t_val + shift * total_time
            if t_try <= 0.02 * total_time or t_try >= 0.98 * total_time:
                continue
            if np.min(np.abs(prefix - t_try)) <= 2e-3:
                continue
            probe = clock.evaluate(grid_nodes, profile, np.array([t_try], dtype=np.float64))
            s_try = float(probe.s[0])
            if not bool(probe.valid[0]) or bool(probe.nonsmooth[0]):
                continue
            if np.min(np.abs(interior_knots - s_try)) <= 5e-3:
                continue
            t_query[idx] = t_try
            break
        else:
            raise AssertionError(f"Failed to locate smooth interior query time near {t_val}")
    clk_q = clock.evaluate(grid_nodes, profile, t_query)
    assert bool(clk_q.profile_valid)
    assert bool(np.all(clk_q.valid))
    assert not bool(np.any(clk_q.nonsmooth))
    rot_q, trans_q, _, _, _ = lieflow.eval_se3_jets_from_tangent(
        DEGREE, knots, base_ctrl_qt, delta_ctrl, np.asarray(clk_q.s, dtype=np.float64), 2
    )
    rng = np.random.default_rng(98765)
    pert_rot = lieflow.so3_to_matrix(lieflow.so3_exp(rng.uniform(-0.22, 0.22, size=(len(t_query), 3))))
    rot_ref = np.einsum("nij,njk->nik", rot_q, pert_rot)
    trans_ref = trans_q + rng.uniform(-0.18, 0.18, size=trans_q.shape)
    return t_query, rot_ref, trans_ref


def _numpy_fixed_grid_time(
    cpu_spec: cp.Problem,
    knots: np.ndarray,
    base_ctrl_qt: np.ndarray,
    delta_ctrl: np.ndarray,
    grid_nodes: np.ndarray,
    v_max: np.ndarray,
    a_max: np.ndarray,
) -> float:
    _, _, xi_s, xi_ss, _ = lieflow.eval_se3_jets_from_tangent(
        DEGREE, knots, base_ctrl_qt, delta_ctrl, grid_nodes, 2
    )
    params = joint_parameters(xi_s, xi_ss, v_max, a_max, xp=np)
    profile = cpu_spec.solve(params).require()
    return float(profile[-1])


def _numpy_moving_time_loss(
    cpu_spec: cp.Problem,
    knots: np.ndarray,
    base_ctrl_qt: np.ndarray,
    delta_ctrl: np.ndarray,
    grid_nodes: np.ndarray,
    v_max: np.ndarray,
    a_max: np.ndarray,
    t_query: np.ndarray,
    rot_ref: np.ndarray,
    trans_ref: np.ndarray,
) -> float:
    _, _, xi_s, xi_ss, _ = lieflow.eval_se3_jets_from_tangent(
        DEGREE, knots, base_ctrl_qt, delta_ctrl, grid_nodes, 2
    )
    params = joint_parameters(xi_s, xi_ss, v_max, a_max, xp=np)
    profile = cpu_spec.solve(params).require()
    clk = clock.evaluate(grid_nodes, profile, t_query)
    s_q = np.asarray(clk.s, dtype=np.float64)
    w_q = np.asarray(clk.w, dtype=np.float64)
    u_q = np.asarray(clk.u, dtype=np.float64)
    rot_t, trans_t, xi_s_t, xi_ss_t, _ = lieflow.eval_se3_jets_from_tangent(
        DEGREE, knots, base_ctrl_qt, delta_ctrl, s_q, 2
    )
    dxi_t = xi_s_t * u_q[:, None] + xi_ss_t * (w_q[:, None] ** 2)
    loss = (
        float(profile[-1])
        + ALPHA * float(np.sum((rot_t - rot_ref) ** 2))
        + BETA * float(np.sum((trans_t - trans_ref) ** 2))
        + GAMMA * float(np.sum(dxi_t ** 2))
    )
    return loss


def _central_fd(fn, delta_ctrl: np.ndarray, step: float = 1e-6) -> np.ndarray:
    grad = np.zeros_like(delta_ctrl, dtype=np.float64)
    for idx in np.ndindex(delta_ctrl.shape):
        plus = delta_ctrl.copy()
        minus = delta_ctrl.copy()
        plus[idx] += step
        minus[idx] -= step
        grad[idx] = (fn(plus) - fn(minus)) / (2.0 * step)
    return grad


def _assert_physical_feasibility(
    grid_nodes: np.ndarray,
    xi_s: np.ndarray,
    xi_ss: np.ndarray,
    profile: np.ndarray,
    v_max: np.ndarray,
    a_max: np.ndarray,
    tol: float,
) -> None:
    k = len(grid_nodes)
    x = profile[:k]
    u = profile[k : 2 * k - 1]
    duration = float(profile[-1])
    assert np.all(np.isfinite(profile))
    assert duration > 0.0
    assert abs(float(x[0])) <= tol
    assert abs(float(x[-1])) <= tol
    assert np.all(x >= -tol)
    speed = np.sqrt(np.maximum(x, 0.0))
    expected_duration = float(np.sum(2.0 * np.diff(grid_nodes) / (speed[:-1] + speed[1:])))
    np.testing.assert_allclose(duration, expected_duration, rtol=1e-4, atol=tol)
    vel_phys = np.abs(xi_s * speed[:, None])
    assert np.all(vel_phys <= v_max[None, :] + tol)
    acc_left = np.abs(xi_s[:-1] * u[:, None] + xi_ss[:-1] * x[:-1, None])
    acc_right = np.abs(xi_s[1:] * u[:, None] + xi_ss[1:] * x[1:, None])
    assert np.all(acc_left <= a_max[None, :] + tol)
    assert np.all(acc_right <= a_max[None, :] + tol)


def test_jax_fixed_grid_se3_chronopath_feasibility_and_fd():
    knots_np, base_np, delta_np, grid_np, v_max_np, a_max_np = _build_scene()
    cpu_spec = rest_to_rest(grid_np, 6, backend="cpu", mu=MU)
    spec, dtype, append_cost = _active_jax_spec(grid_np)
    x64 = dtype == jnp.float64

    knots_j = jnp.asarray(knots_np, dtype=dtype)
    base_j = jnp.asarray(base_np, dtype=dtype)
    delta_j = jnp.asarray(delta_np, dtype=dtype)
    grid_j = jnp.asarray(grid_np, dtype=dtype)
    v_max_j = jnp.asarray(v_max_np, dtype=dtype)
    a_max_j = jnp.asarray(a_max_np, dtype=dtype)

    def duration_with_aux(delta_in: jax.Array):
        rot, trans, xi_s, xi_ss = chronopath_se3_jets(DEGREE, knots_j, base_j, delta_in, grid_j)
        params = _pack_params_jax(xi_s, xi_ss, v_max_j, a_max_j, append_cost)
        profile = cp_jax.solve(spec, params)
        return profile[-1], (rot, trans, xi_s, xi_ss, profile)

    (t_eager, aux_eager), grad_eager = jax.value_and_grad(duration_with_aux, has_aux=True)(delta_j)
    (t_jit, aux_jit), grad_jit = jax.jit(jax.value_and_grad(duration_with_aux, has_aux=True))(
        delta_j
    )
    rot, trans, xi_s, xi_ss, profile = aux_jit
    assert rot.shape == (NUM_GRID, 3, 3) and rot.dtype == dtype
    assert trans.shape == (NUM_GRID, 3) and trans.dtype == dtype
    assert xi_s.shape == (NUM_GRID, 6) and xi_s.dtype == dtype
    assert xi_ss.shape == (NUM_GRID, 6) and xi_ss.dtype == dtype
    assert t_jit.dtype == dtype and grad_jit.dtype == dtype
    assert np.all(np.isfinite(np.asarray(grad_eager)))
    assert np.all(np.isfinite(np.asarray(grad_jit)))

    parity_tol = 1e-12 if x64 else 1e-5
    np.testing.assert_allclose(np.asarray(t_eager), np.asarray(t_jit), atol=parity_tol, rtol=parity_tol)
    np.testing.assert_allclose(
        np.asarray(grad_eager), np.asarray(grad_jit), atol=parity_tol, rtol=parity_tol
    )

    _assert_physical_feasibility(
        grid_np,
        np.asarray(xi_s, dtype=np.float64),
        np.asarray(xi_ss, dtype=np.float64),
        np.asarray(profile, dtype=np.float64),
        v_max_np,
        a_max_np,
        tol=1e-6 if x64 else 1e-3,
    )

    ref_time = _numpy_fixed_grid_time(
        cpu_spec, knots_np, base_np, delta_np, grid_np, v_max_np, a_max_np
    )
    fd_np = _central_fd(
        lambda d: _numpy_fixed_grid_time(cpu_spec, knots_np, base_np, d, grid_np, v_max_np, a_max_np),
        delta_np,
    )
    if x64:
        np.testing.assert_allclose(float(t_jit), ref_time, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(
            np.asarray(grad_eager, dtype=np.float64), fd_np, atol=1e-6, rtol=1e-5
        )
        np.testing.assert_allclose(
            np.asarray(grad_jit, dtype=np.float64), fd_np, atol=1e-6, rtol=1e-5
        )
    else:
        np.testing.assert_allclose(float(t_jit), ref_time, atol=2e-3, rtol=2e-3)
        np.testing.assert_allclose(
            np.asarray(grad_jit, dtype=np.float64), fd_np, atol=5e-3, rtol=5e-3
        )


def test_jax_moving_time_s_query_coupled_gradient_eager_and_jit():
    knots_np, base_np, delta_np, grid_np, v_max_np, a_max_np = _build_scene()
    cpu_spec = rest_to_rest(grid_np, 6, backend="cpu", mu=MU)
    spec, dtype, append_cost = _active_jax_spec(grid_np)
    x64 = dtype == jnp.float64
    t_query_np, rot_ref_np, trans_ref_np = _select_smooth_query_times(
        cpu_spec, knots_np, base_np, delta_np, grid_np, v_max_np, a_max_np
    )

    knots_j = jnp.asarray(knots_np, dtype=dtype)
    base_j = jnp.asarray(base_np, dtype=dtype)
    delta_j = jnp.asarray(delta_np, dtype=dtype)
    grid_j = jnp.asarray(grid_np, dtype=dtype)
    v_max_j = jnp.asarray(v_max_np, dtype=dtype)
    a_max_j = jnp.asarray(a_max_np, dtype=dtype)
    t_query_j = jnp.asarray(t_query_np, dtype=dtype)
    rot_ref_j = jnp.asarray(rot_ref_np, dtype=dtype)
    trans_ref_j = jnp.asarray(trans_ref_np, dtype=dtype)

    def moving_loss(delta_in: jax.Array, stop_s_query: bool = False):
        _, _, xi_s, xi_ss = chronopath_se3_jets(DEGREE, knots_j, base_j, delta_in, grid_j)
        params = _pack_params_jax(xi_s, xi_ss, v_max_j, a_max_j, append_cost)
        profile = cp_jax.solve(spec, params)
        clk = clock.evaluate(grid_j, profile, t_query_j)
        s_q = jax.lax.stop_gradient(clk.s) if stop_s_query else clk.s
        rot_t, trans_t, xi_s_t, xi_ss_t = chronopath_se3_jets(DEGREE, knots_j, base_j, delta_in, s_q)
        xi_t = xi_s_t * clk.w[:, None]
        dxi_t = xi_s_t * clk.u[:, None] + xi_ss_t * (clk.w[:, None] ** 2)
        loss = (
            profile[-1]
            + ALPHA * jnp.sum((rot_t - rot_ref_j) ** 2)
            + BETA * jnp.sum((trans_t - trans_ref_j) ** 2)
            + GAMMA * jnp.sum(dxi_t ** 2)
        )
        return loss, (clk.profile_valid, clk.valid, clk.nonsmooth, xi_t)

    (val_eager, aux_eager), grad_eager = jax.value_and_grad(
        lambda d: moving_loss(d, stop_s_query=False), has_aux=True
    )(delta_j)
    (val_jit, aux_jit), grad_jit = jax.jit(
        jax.value_and_grad(lambda d: moving_loss(d, stop_s_query=False), has_aux=True)
    )(delta_j)
    (_, _), grad_direct = jax.jit(
        jax.value_and_grad(lambda d: moving_loss(d, stop_s_query=True), has_aux=True)
    )(delta_j)

    for aux in (aux_eager, aux_jit):
        profile_valid, valid, nonsmooth, xi_t = aux
        assert bool(profile_valid)
        assert bool(np.all(np.asarray(valid)))
        assert not bool(np.any(np.asarray(nonsmooth)))
        assert np.all(np.abs(np.asarray(xi_t, dtype=np.float64)) <= v_max_np[None, :] + 1e-3)

    assert val_eager.dtype == dtype and val_jit.dtype == dtype
    assert grad_eager.dtype == dtype and grad_jit.dtype == dtype
    assert np.all(np.isfinite(np.asarray(grad_eager)))
    assert np.all(np.isfinite(np.asarray(grad_jit)))
    assert float(np.max(np.abs(np.asarray(grad_jit) - np.asarray(grad_direct)))) > 1e-3

    parity_tol = 1e-12 if x64 else 1e-5
    np.testing.assert_allclose(np.asarray(val_eager), np.asarray(val_jit), atol=parity_tol, rtol=parity_tol)
    np.testing.assert_allclose(
        np.asarray(grad_eager), np.asarray(grad_jit), atol=parity_tol, rtol=parity_tol
    )

    ref_loss = _numpy_moving_time_loss(
        cpu_spec,
        knots_np,
        base_np,
        delta_np,
        grid_np,
        v_max_np,
        a_max_np,
        t_query_np,
        rot_ref_np,
        trans_ref_np,
    )
    fd_np = _central_fd(
        lambda d: _numpy_moving_time_loss(
            cpu_spec,
            knots_np,
            base_np,
            d,
            grid_np,
            v_max_np,
            a_max_np,
            t_query_np,
            rot_ref_np,
            trans_ref_np,
        ),
        delta_np,
    )
    if x64:
        np.testing.assert_allclose(float(val_jit), ref_loss, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(
            np.asarray(grad_eager, dtype=np.float64), fd_np, atol=1e-6, rtol=1e-5
        )
        np.testing.assert_allclose(
            np.asarray(grad_jit, dtype=np.float64), fd_np, atol=1e-6, rtol=1e-5
        )
    else:
        np.testing.assert_allclose(float(val_jit), ref_loss, atol=2e-3, rtol=2e-3)
        np.testing.assert_allclose(
            np.asarray(grad_jit, dtype=np.float64), fd_np, atol=5e-3, rtol=5e-3
        )

    def scalar_moving_loss(delta_in: jax.Array):
        _, _, xi_s, xi_ss = chronopath_se3_jets(DEGREE, knots_j, base_j, delta_in, grid_j)
        params = _pack_params_jax(xi_s, xi_ss, v_max_j, a_max_j, append_cost)
        profile = cp_jax.solve(spec, params)
        clk = clock.evaluate(grid_j, profile, t_query_j[1])
        rot_sc, trans_sc, xi_s_sc, xi_ss_sc = chronopath_se3_jets(
            DEGREE, knots_j, base_j, delta_in, clk.s
        )
        dxi_sc = xi_s_sc * clk.u + xi_ss_sc * (clk.w ** 2)
        return (
            profile[-1]
            + ALPHA * jnp.sum((rot_sc - rot_ref_j[1]) ** 2)
            + BETA * jnp.sum((trans_sc - trans_ref_j[1]) ** 2)
            + GAMMA * jnp.sum(dxi_sc ** 2)
        )

    val_sc, grad_sc = jax.jit(jax.value_and_grad(scalar_moving_loss))(delta_j)
    assert val_sc.dtype == dtype and grad_sc.dtype == dtype
    fd_sc = _central_fd(
        lambda d: _numpy_moving_time_loss(
            cpu_spec,
            knots_np,
            base_np,
            d,
            grid_np,
            v_max_np,
            a_max_np,
            t_query_np[1:2],
            rot_ref_np[1:2],
            trans_ref_np[1:2],
        ),
        delta_np,
    )
    if x64:
        np.testing.assert_allclose(
            np.asarray(grad_sc, dtype=np.float64), fd_sc, atol=1e-6, rtol=1e-5
        )
    else:
        np.testing.assert_allclose(
            np.asarray(grad_sc, dtype=np.float64), fd_sc, atol=5e-3, rtol=5e-3
        )

    batch_delta = jnp.stack([delta_j, delta_j * 0.92])
    (b_vals, _), b_grads = jax.jit(
        jax.vmap(jax.value_and_grad(lambda d: moving_loss(d, stop_s_query=False), has_aux=True))
    )(batch_delta)
    np.testing.assert_allclose(np.asarray(b_vals[0]), np.asarray(val_jit), atol=parity_tol, rtol=parity_tol)
    np.testing.assert_allclose(
        np.asarray(b_grads[0]), np.asarray(grad_jit), atol=parity_tol, rtol=parity_tol
    )


def test_jax_min_time_se3_trajectory_optimization():
    knots_np, base_np, delta_init_np, grid_np, v_max_np, a_max_np = _build_scene()
    delta_init_np = delta_init_np.copy()
    delta_init_np[0] = 0.0
    delta_init_np[-1] = 0.0
    spec, dtype, append_cost = _active_jax_spec(grid_np)
    x64 = dtype == jnp.float64

    knots_j = jnp.asarray(knots_np, dtype=dtype)
    base_j = jnp.asarray(base_np, dtype=dtype)
    grid_j = jnp.asarray(grid_np, dtype=dtype)
    v_max_j = jnp.asarray(v_max_np, dtype=dtype)
    a_max_j = jnp.asarray(a_max_np, dtype=dtype)
    delta_j = jnp.asarray(delta_init_np, dtype=dtype)

    reg_weight = 1e-3
    step_size = 0.025
    num_steps = 12

    def objective(delta_in: jax.Array):
        _, _, xi_s, xi_ss = chronopath_se3_jets(DEGREE, knots_j, base_j, delta_in, grid_j)
        params = _pack_params_jax(xi_s, xi_ss, v_max_j, a_max_j, append_cost)
        profile = cp_jax.solve(spec, params)
        duration = profile[-1]
        loss = duration + reg_weight * jnp.sum(delta_in[1:-1] ** 2)
        return loss, duration

    @jax.jit
    def step(delta_in: jax.Array):
        (_, duration), grad = jax.value_and_grad(objective, has_aux=True)(delta_in)
        updated = delta_in.at[1:-1].add(-step_size * grad[1:-1])
        updated = updated.at[0].set(0.0).at[-1].set(0.0)
        return updated, duration, grad

    durations: list[float] = []
    for _ in range(num_steps):
        delta_j, duration, grad = step(delta_j)
        assert np.isfinite(float(duration))
        assert np.all(np.isfinite(np.asarray(grad)))
        durations.append(float(duration))

    _, _, xi_s_final, xi_ss_final = chronopath_se3_jets(DEGREE, knots_j, base_j, delta_j, grid_j)
    params_final = _pack_params_jax(xi_s_final, xi_ss_final, v_max_j, a_max_j, append_cost)
    profile_final = cp_jax.solve(spec, params_final)
    durations.append(float(profile_final[-1]))

    assert np.all(np.isfinite(durations))
    assert np.all(np.diff(durations) < 0.0)
    assert durations[-1] < durations[0] * 0.97
    np.testing.assert_array_equal(np.asarray(delta_j[0]), np.zeros(6, dtype=np.dtype(dtype)))
    np.testing.assert_array_equal(np.asarray(delta_j[-1]), np.zeros(6, dtype=np.dtype(dtype)))
    _assert_physical_feasibility(
        grid_np,
        np.asarray(xi_s_final, dtype=np.float64),
        np.asarray(xi_ss_final, dtype=np.float64),
        np.asarray(profile_final, dtype=np.float64),
        v_max_np,
        a_max_np,
        tol=1e-6 if x64 else 1e-3,
    )
