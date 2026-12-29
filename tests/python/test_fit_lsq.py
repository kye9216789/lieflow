import numpy as np
import pytest

import lieflow
from lieflow import (
    DomainError,
    FitResult,
    SE3Spline,
    SO3Spline,
    _core,
)


def _make_so3_chain(rng: np.random.Generator, n: int, step: float = 0.3) -> np.ndarray:
    poses = np.zeros((n, 4), dtype=np.float64)
    poses[0] = lieflow.so3_exp(rng.uniform(-0.4, 0.4, size=(3,)))
    for i in range(1, n):
        poses[i] = lieflow.so3_rplus(poses[i - 1], rng.uniform(-step, step, size=(3,)))
    return poses


def _make_se3_chain(
    rng: np.random.Generator, n: int, trans_step: float = 0.45, rot_step: float = 0.25
) -> np.ndarray:
    poses = np.zeros((n, 7), dtype=np.float64)
    xi0 = np.concatenate([rng.uniform(-0.5, 0.5, size=(3,)), rng.uniform(-0.3, 0.3, size=(3,))])
    poses[0] = lieflow.se3_exp(xi0)
    for i in range(1, n):
        dxi = np.concatenate(
            [
                rng.uniform(-trans_step, trans_step, size=(3,)),
                rng.uniform(-rot_step, rot_step, size=(3,)),
            ]
        )
        poses[i] = lieflow.se3_rplus(poses[i - 1], dxi)
    return poses


@pytest.mark.parametrize("degree", [2, 3, 4])
def test_so3_fit_lsq_exact_recovery_and_classmethod(degree: int):
    rng = np.random.default_rng(1000 + degree)
    n_ctrl = degree + 5
    gt_ctrl = _make_so3_chain(rng, n_ctrl, step=0.32)
    gt = SO3Spline.uniform_clamped(degree, gt_ctrl)
    params = np.linspace(0.0, 1.0, n_ctrl * 3, dtype=np.float64)
    targets = gt.eval(params)
    init = lieflow.so3_rplus(gt_ctrl, rng.uniform(-0.15, 0.15, size=(n_ctrl, 3)))

    res = lieflow.fit_so3_lsq(degree, gt.knots, params, targets, initial_ctrl=init)
    assert isinstance(res, FitResult)
    assert isinstance(res.spline, SO3Spline)
    assert res.converged
    assert res.final_cost <= 1e-22
    assert res.max_residual_norm <= 1e-11
    assert res.grad_norm <= 1e-10
    assert res.final_cost <= res.initial_cost

    test_u = np.linspace(0.0, 1.0, 51, dtype=np.float64)
    fit_mats = lieflow.so3_to_matrix(res.spline.eval(test_u))
    gt_mats = lieflow.so3_to_matrix(gt.eval(test_u))
    np.testing.assert_allclose(fit_mats, gt_mats, atol=1e-11)

    res_cls = SO3Spline.fit_lsq(degree, gt.knots, params, targets)
    assert res_cls.converged
    assert res_cls.final_cost <= 1e-22
    np.testing.assert_allclose(
        lieflow.so3_to_matrix(res_cls.spline.eval(test_u)), gt_mats, atol=1e-11
    )


@pytest.mark.parametrize("degree", [2, 3, 4])
def test_se3_fit_lsq_exact_recovery_and_classmethod(degree: int):
    rng = np.random.default_rng(2000 + degree)
    n_ctrl = degree + 5
    gt_ctrl = _make_se3_chain(rng, n_ctrl)
    gt = SE3Spline.uniform_clamped(degree, gt_ctrl)
    params = np.linspace(0.0, 1.0, n_ctrl * 3, dtype=np.float64)
    targets = gt.eval(params)
    init = lieflow.se3_rplus(gt_ctrl, rng.uniform(-0.15, 0.15, size=(n_ctrl, 6)))

    res = lieflow.fit_se3_lsq(degree, gt.knots, params, targets, initial_ctrl=init)
    assert isinstance(res, FitResult)
    assert isinstance(res.spline, SE3Spline)
    assert res.converged
    assert res.final_cost <= 1e-22
    assert res.max_residual_norm <= 1e-11
    assert res.grad_norm <= 1e-10

    test_u = np.linspace(0.0, 1.0, 51, dtype=np.float64)
    fit_mats = lieflow.se3_to_matrix(res.spline.eval(test_u))
    gt_mats = lieflow.se3_to_matrix(gt.eval(test_u))
    np.testing.assert_allclose(fit_mats, gt_mats, atol=1e-11)

    res_cls = SE3Spline.fit_lsq(degree, gt.knots, params, targets)
    assert res_cls.converged
    assert res_cls.final_cost <= 1e-22
    np.testing.assert_allclose(
        lieflow.se3_to_matrix(res_cls.spline.eval(test_u)), gt_mats, atol=1e-11
    )


def test_se3_pinned_c2_chunk_stitching_python():
    rng = np.random.default_rng(3030)
    degree = 3
    dt = 0.25
    n1 = 8
    n2 = 9

    ctrl1 = _make_se3_chain(rng, n1)
    chunk1 = SE3Spline.uniform_open(degree, ctrl1, dt=dt, t0=0.0)
    t_j = chunk1.domain[1]

    ctrl2_gt = np.zeros((n2, 7), dtype=np.float64)
    ctrl2_gt[:degree] = ctrl1[-degree:]
    for i in range(degree, n2):
        dxi = np.concatenate(
            [rng.uniform(-0.4, 0.4, size=(3,)), rng.uniform(-0.2, 0.2, size=(3,))]
        )
        ctrl2_gt[i] = lieflow.se3_rplus(ctrl2_gt[i - 1], dxi)

    chunk2_gt = SE3Spline.uniform_open(degree, ctrl2_gt, dt=dt, t0=t_j)
    params2 = np.linspace(chunk2_gt.domain[0], chunk2_gt.domain[1], 36, dtype=np.float64)
    targets2 = lieflow.se3_rplus(
        chunk2_gt.eval(params2), rng.uniform(-0.01, 0.01, size=(params2.shape[0], 6))
    )

    init2 = ctrl2_gt.copy()
    init2[degree:] = lieflow.se3_rplus(
        init2[degree:], rng.uniform(-0.2, 0.2, size=(n2 - degree, 6))
    )

    res = SE3Spline.fit_lsq(
        degree,
        chunk2_gt.knots,
        params2,
        targets2,
        initial_ctrl=init2,
        pin_start=degree,
        rel_cost_tol=0.0,
    )
    assert res.converged
    assert res.grad_norm <= 1e-10
    np.testing.assert_array_equal(res.spline.control_poses[:degree], init2[:degree])

    qt1, rot1, trans1, vel1, acc1, _ = chunk1.eval_jets(np.array([t_j]), max_order=2)
    qt2, rot2, trans2, vel2, acc2, _ = res.spline.eval_jets(np.array([t_j]), max_order=2)
    np.testing.assert_allclose(rot1, rot2, atol=1e-11)
    np.testing.assert_allclose(trans1, trans2, atol=1e-11)
    np.testing.assert_allclose(vel1, vel2, atol=1e-11)
    np.testing.assert_allclose(acc1, acc2, atol=1e-11)
    assert qt1.shape == qt2.shape == (1, 7)


def test_weighted_and_smoothness_fit_python():
    rng = np.random.default_rng(4040)
    degree = 3
    n_ctrl = 8
    gt_ctrl = _make_se3_chain(rng, n_ctrl)
    gt = SE3Spline.uniform_clamped(degree, gt_ctrl)
    params = np.linspace(0.0, 1.0, 30, dtype=np.float64)
    targets = gt.eval(params).copy()
    weights = np.ones(params.shape[0], dtype=np.float64)
    targets[7] = lieflow.se3_rplus(targets[7], np.array([3.0, -2.0, 1.5, 0.8, -0.5, 0.4]))
    weights[7] = 0.0

    res = lieflow.fit_se3_lsq(
        degree,
        gt.knots,
        params,
        targets,
        sample_weights=weights,
    )
    assert res.converged
    assert res.final_cost <= 1e-22
    assert res.max_residual_norm > 1.0

    noisy = lieflow.se3_rplus(gt.eval(params), rng.uniform(-0.02, 0.02, size=(params.shape[0], 6)))
    res_smooth = lieflow.fit_se3_lsq(
        degree,
        gt.knots,
        params,
        noisy,
        smoothness_weight=0.2,
        rel_cost_tol=0.0,
        max_iters=100,
    )
    assert res_smooth.converged
    assert res_smooth.grad_norm <= 1e-10


def test_fit_non_contiguous_rejection_and_error_mapping():
    rng = np.random.default_rng(5050)
    degree = 3
    n_ctrl = 7
    ctrl_so3 = _make_so3_chain(rng, n_ctrl)
    sp_so3 = SO3Spline.uniform_clamped(degree, ctrl_so3)
    params = np.linspace(0.0, 1.0, 15, dtype=np.float64)
    targets_so3 = sp_so3.eval(params)

    f_targets = np.asfortranarray(targets_so3)
    with pytest.raises(DomainError):
        _core.fit_so3_lsq(degree, sp_so3.knots, params, f_targets)

    strided_params = np.linspace(0.0, 1.0, 30, dtype=np.float64)[::2]
    with pytest.raises(DomainError):
        _core.fit_so3_lsq(degree, sp_so3.knots, strided_params, targets_so3)

    ctrl_se3 = _make_se3_chain(rng, n_ctrl)
    sp_se3 = SE3Spline.uniform_clamped(degree, ctrl_se3)
    targets_se3 = sp_se3.eval(params)
    with pytest.raises(DomainError):
        _core.fit_se3_lsq(degree, sp_se3.knots, params, np.asfortranarray(targets_se3))

    with pytest.raises(DomainError):
        lieflow.fit_so3_lsq(
            degree, sp_so3.knots, params, targets_so3, initial_ctrl=ctrl_so3, pin_start=4, pin_end=3
        )
    with pytest.raises(DomainError):
        lieflow.fit_so3_lsq(degree, sp_so3.knots, params, targets_so3, pin_start=1)
    with pytest.raises(DomainError):
        bad_w = np.ones_like(params)
        bad_w[0] = -1.0
        lieflow.fit_so3_lsq(degree, sp_so3.knots, params, targets_so3, sample_weights=bad_w)
    with pytest.raises(DomainError):
        bad_p = params.copy()
        bad_p[0] = 2.0
        lieflow.fit_se3_lsq(degree, sp_se3.knots, bad_p, targets_se3)
    with pytest.raises(DomainError):
        lieflow.fit_se3_lsq(degree, sp_se3.knots, params, targets_se3[:5])
