from __future__ import annotations

import numpy as np
import torch

import chronopath as cp
from chronopath import clock, resident
from chronopath.kinematics import joint_parameters, rest_to_rest
import chronopath.torch as cp_torch
import lieflow
from lieflow.torch import chronopath_se3_jets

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


def _select_smooth_query_times(
    spec: cp.Problem,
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
    profile = spec.solve(params).require()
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
    spec: cp.Problem,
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
    profile = spec.solve(params).require()
    return float(profile[-1])


def _numpy_moving_time_loss(
    spec: cp.Problem,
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
    profile = spec.solve(params).require()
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
    np.testing.assert_allclose(duration, expected_duration, rtol=1e-5, atol=tol)
    vel_phys = np.abs(xi_s * speed[:, None])
    assert np.all(vel_phys <= v_max[None, :] + tol)
    acc_left = np.abs(xi_s[:-1] * u[:, None] + xi_ss[:-1] * x[:-1, None])
    acc_right = np.abs(xi_s[1:] * u[:, None] + xi_ss[1:] * x[1:, None])
    assert np.all(acc_left <= a_max[None, :] + tol)
    assert np.all(acc_right <= a_max[None, :] + tol)


def test_torch_fixed_grid_se3_chronopath_feasibility_and_fd():
    knots_np, base_np, delta_np, grid_np, v_max_np, a_max_np = _build_scene()
    spec = rest_to_rest(grid_np, 6, backend="cpu", mu=MU)

    knots = torch.tensor(knots_np, dtype=torch.float64)
    base = torch.tensor(base_np, dtype=torch.float64)
    delta = torch.tensor(delta_np, dtype=torch.float64, requires_grad=True)
    grid = torch.tensor(grid_np, dtype=torch.float64)
    v_max = torch.tensor(v_max_np, dtype=torch.float64)
    a_max = torch.tensor(a_max_np, dtype=torch.float64)

    rot, trans, xi_s, xi_ss = chronopath_se3_jets(DEGREE, knots, base, delta, grid)
    for tensor, shape in (
        (rot, (NUM_GRID, 3, 3)),
        (trans, (NUM_GRID, 3)),
        (xi_s, (NUM_GRID, 6)),
        (xi_ss, (NUM_GRID, 6)),
    ):
        assert tensor.shape == shape
        assert tensor.is_contiguous()

    params = joint_parameters(xi_s, xi_ss, v_max, a_max, xp=torch)
    profile = cp_torch.solve(spec, params)
    duration = profile[-1]
    assert torch.isfinite(profile).all()
    assert float(duration.detach()) > 0.0

    _assert_physical_feasibility(
        grid_np,
        xi_s.detach().numpy(),
        xi_ss.detach().numpy(),
        profile.detach().numpy(),
        v_max_np,
        a_max_np,
        tol=1e-6,
    )

    (grad_delta,) = torch.autograd.grad(duration, delta)
    grad_np = grad_delta.detach().numpy()
    assert np.all(np.isfinite(grad_np))

    fd_np = _central_fd(
        lambda d: _numpy_fixed_grid_time(spec, knots_np, base_np, d, grid_np, v_max_np, a_max_np),
        delta_np,
    )
    np.testing.assert_allclose(grad_np, fd_np, atol=1e-6, rtol=1e-5)


def test_torch_moving_time_s_query_coupled_gradient_vs_fd():
    knots_np, base_np, delta_np, grid_np, v_max_np, a_max_np = _build_scene()
    spec = rest_to_rest(grid_np, 6, backend="cpu", mu=MU)
    t_query_np, rot_ref_np, trans_ref_np = _select_smooth_query_times(
        spec, knots_np, base_np, delta_np, grid_np, v_max_np, a_max_np
    )

    knots = torch.tensor(knots_np, dtype=torch.float64)
    base = torch.tensor(base_np, dtype=torch.float64)
    grid = torch.tensor(grid_np, dtype=torch.float64)
    v_max = torch.tensor(v_max_np, dtype=torch.float64)
    a_max = torch.tensor(a_max_np, dtype=torch.float64)
    t_query = torch.tensor(t_query_np, dtype=torch.float64)
    rot_ref = torch.tensor(rot_ref_np, dtype=torch.float64)
    trans_ref = torch.tensor(trans_ref_np, dtype=torch.float64)

    def eval_loss(delta_in: torch.Tensor, detach_s_query: bool = False):
        _, _, xi_s, xi_ss = chronopath_se3_jets(DEGREE, knots, base, delta_in, grid)
        params = joint_parameters(xi_s, xi_ss, v_max, a_max, xp=torch)
        profile = cp_torch.solve(spec, params)
        clk = clock.evaluate(grid, profile, t_query)
        assert bool(clk.profile_valid)
        assert bool(clk.valid.all())
        assert not bool(clk.nonsmooth.any())
        s_q = clk.s.detach() if detach_s_query else clk.s
        rot_t, trans_t, xi_s_t, xi_ss_t = chronopath_se3_jets(DEGREE, knots, base, delta_in, s_q)
        xi_t = xi_s_t * clk.w[:, None]
        dxi_t = xi_s_t * clk.u[:, None] + xi_ss_t * (clk.w[:, None] ** 2)
        assert torch.all(torch.abs(xi_t) <= v_max[None, :] + 1e-4)
        loss = (
            profile[-1]
            + ALPHA * torch.sum((rot_t - rot_ref) ** 2)
            + BETA * torch.sum((trans_t - trans_ref) ** 2)
            + GAMMA * torch.sum(dxi_t ** 2)
        )
        return loss, clk.s

    delta = torch.tensor(delta_np, dtype=torch.float64, requires_grad=True)
    loss, _ = eval_loss(delta, detach_s_query=False)
    (grad_coupled,) = torch.autograd.grad(loss, delta)
    grad_coupled_np = grad_coupled.detach().numpy()

    delta_direct = torch.tensor(delta_np, dtype=torch.float64, requires_grad=True)
    loss_direct, _ = eval_loss(delta_direct, detach_s_query=True)
    (grad_direct,) = torch.autograd.grad(loss_direct, delta_direct)
    assert float(torch.max(torch.abs(grad_coupled - grad_direct))) > 1e-3

    fd_np = _central_fd(
        lambda d: _numpy_moving_time_loss(
            spec,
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
    np.testing.assert_allclose(grad_coupled_np, fd_np, atol=1e-6, rtol=1e-5)

    t_scalar = torch.tensor(float(t_query_np[1]), dtype=torch.float64)
    delta_scalar = torch.tensor(delta_np, dtype=torch.float64, requires_grad=True)
    _, _, xi_s_sc, xi_ss_sc = chronopath_se3_jets(DEGREE, knots, base, delta_scalar, grid)
    prof_sc = cp_torch.solve(spec, joint_parameters(xi_s_sc, xi_ss_sc, v_max, a_max, xp=torch))
    clk_sc = clock.evaluate(grid, prof_sc, t_scalar)
    assert clk_sc.s.shape == ()
    rot_sc, trans_sc, xi_s_t_sc, xi_ss_t_sc = chronopath_se3_jets(
        DEGREE, knots, base, delta_scalar, clk_sc.s
    )
    assert rot_sc.shape == (3, 3) and trans_sc.shape == (3,)
    assert xi_s_t_sc.shape == (6,) and xi_ss_t_sc.shape == (6,)
    dxi_sc = xi_s_t_sc * clk_sc.u + xi_ss_t_sc * (clk_sc.w ** 2)
    loss_sc = (
        prof_sc[-1]
        + ALPHA * torch.sum((rot_sc - rot_ref[1]) ** 2)
        + BETA * torch.sum((trans_sc - trans_ref[1]) ** 2)
        + GAMMA * torch.sum(dxi_sc ** 2)
    )
    (grad_sc,) = torch.autograd.grad(loss_sc, delta_scalar)
    fd_sc = _central_fd(
        lambda d: _numpy_moving_time_loss(
            spec,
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
    np.testing.assert_allclose(grad_sc.detach().numpy(), fd_sc, atol=1e-6, rtol=1e-5)


def test_torch_fp32_moving_time_parity():
    knots_np, base_np, delta_np, grid_np, v_max_np, a_max_np = _build_scene()
    cpu_spec = rest_to_rest(grid_np, 6, backend="cpu", mu=MU)
    t_query_np, rot_ref_np, trans_ref_np = _select_smooth_query_times(
        cpu_spec, knots_np, base_np, delta_np, grid_np, v_max_np, a_max_np
    )

    def run_loss(dtype: torch.dtype, use_metal: bool, device: str = "cpu") -> tuple[float, np.ndarray]:
        knots = torch.tensor(knots_np, dtype=dtype, device=device)
        base = torch.tensor(base_np, dtype=dtype, device=device)
        delta = torch.tensor(delta_np, dtype=dtype, device=device, requires_grad=True)
        grid = torch.tensor(grid_np, dtype=dtype, device=device)
        v_max = torch.tensor(v_max_np, dtype=dtype, device=device)
        a_max = torch.tensor(a_max_np, dtype=dtype, device=device)
        t_query = torch.tensor(t_query_np, dtype=dtype, device=device)
        rot_ref = torch.tensor(rot_ref_np, dtype=dtype, device=device)
        trans_ref = torch.tensor(trans_ref_np, dtype=dtype, device=device)

        _, _, xi_s, xi_ss = chronopath_se3_jets(DEGREE, knots, base, delta, grid)
        params = joint_parameters(xi_s, xi_ss, v_max, a_max, xp=torch)
        if dtype == torch.float64:
            profile = cp_torch.solve(cpu_spec, params)
        elif use_metal:
            metal_spec = rest_to_rest(grid_np, 6, backend="metal", mu=MU)
            profile = cp_torch.solve(metal_spec, params)
        else:
            res = resident.solve(cpu_spec, params[None, :])
            assert bool(res.feasible.all())
            profile = res.profile[0]
        clk = clock.evaluate(grid, profile, t_query)
        assert bool(clk.profile_valid) and bool(clk.valid.all())
        rot_t, trans_t, xi_s_t, xi_ss_t = chronopath_se3_jets(DEGREE, knots, base, delta, clk.s)
        dxi_t = xi_s_t * clk.u[:, None] + xi_ss_t * (clk.w[:, None] ** 2)
        loss = (
            profile[-1]
            + ALPHA * torch.sum((rot_t - rot_ref) ** 2)
            + BETA * torch.sum((trans_t - trans_ref) ** 2)
            + GAMMA * torch.sum(dxi_t ** 2)
        )
        (grad,) = torch.autograd.grad(loss, delta)
        assert grad.dtype == dtype and grad.device.type == device
        return float(loss.detach().cpu()), grad.detach().cpu().to(torch.float64).numpy()

    loss64, grad64 = run_loss(torch.float64, use_metal=False, device="cpu")
    loss32, grad32 = run_loss(torch.float32, use_metal=cp.has_metal(), device="cpu")
    assert np.isfinite(loss32) and np.all(np.isfinite(grad32))
    np.testing.assert_allclose(loss32, loss64, atol=2e-3, rtol=2e-3)
    np.testing.assert_allclose(grad32, grad64, atol=5e-3, rtol=5e-3)

    if cp.has_metal() and torch.backends.mps.is_available():
        loss_mps, grad_mps = run_loss(torch.float32, use_metal=True, device="mps")
        assert np.isfinite(loss_mps) and np.all(np.isfinite(grad_mps))
        np.testing.assert_allclose(loss_mps, loss64, atol=2e-3, rtol=2e-3)
        np.testing.assert_allclose(grad_mps, grad64, atol=5e-3, rtol=5e-3)


def test_torch_min_time_se3_trajectory_optimization():
    knots_np, base_np, delta_init_np, grid_np, v_max_np, a_max_np = _build_scene()
    delta_init_np = delta_init_np.copy()
    delta_init_np[0] = 0.0
    delta_init_np[-1] = 0.0
    spec = rest_to_rest(grid_np, 6, backend="cpu", mu=MU)

    knots = torch.tensor(knots_np, dtype=torch.float64)
    base = torch.tensor(base_np, dtype=torch.float64)
    grid = torch.tensor(grid_np, dtype=torch.float64)
    v_max = torch.tensor(v_max_np, dtype=torch.float64)
    a_max = torch.tensor(a_max_np, dtype=torch.float64)
    delta = torch.tensor(delta_init_np, dtype=torch.float64, requires_grad=True)

    reg_weight = 1e-3
    step_size = 0.025
    num_steps = 12
    durations: list[float] = []

    for _ in range(num_steps):
        _, _, xi_s, xi_ss = chronopath_se3_jets(DEGREE, knots, base, delta, grid)
        params = joint_parameters(xi_s, xi_ss, v_max, a_max, xp=torch)
        profile = cp_torch.solve(spec, params)
        duration = profile[-1]
        objective = duration + reg_weight * torch.sum(delta[1:-1] ** 2)
        (grad,) = torch.autograd.grad(objective, delta)
        assert torch.isfinite(duration) and torch.isfinite(grad).all()
        durations.append(float(duration.detach()))
        with torch.no_grad():
            delta[1:-1] -= step_size * grad[1:-1]
            delta[0].zero_()
            delta[-1].zero_()

    with torch.no_grad():
        _, _, xi_s_final, xi_ss_final = chronopath_se3_jets(DEGREE, knots, base, delta, grid)
        params_final = joint_parameters(xi_s_final, xi_ss_final, v_max, a_max, xp=torch)
        profile_final = cp_torch.solve(spec, params_final)
        durations.append(float(profile_final[-1]))

    assert np.all(np.isfinite(durations))
    assert np.all(np.diff(durations) < 0.0)
    assert durations[-1] < durations[0] * 0.97
    np.testing.assert_array_equal(delta[0].detach().numpy(), np.zeros(6))
    np.testing.assert_array_equal(delta[-1].detach().numpy(), np.zeros(6))
    _assert_physical_feasibility(
        grid_np,
        xi_s_final.numpy(),
        xi_ss_final.numpy(),
        profile_final.numpy(),
        v_max_np,
        a_max_np,
        tol=1e-6,
    )
