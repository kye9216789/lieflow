import numpy as np
import pytest

import lieflow
from lieflow import (
    BasisError,
    DomainError,
    LieError,
    NumericalOverflowError,
    SE3Spline,
    SO3Spline,
    SingularityError,
    _core,
)


def _csr_to_dense(data, indices, indptr, nrows, ncols):
    dense = np.zeros((nrows, ncols), dtype=np.float64)
    for row in range(nrows):
        start = int(indptr[row])
        end = int(indptr[row + 1])
        dense[row, indices[start:end]] = data[start:end]
    return dense


def _so3_vee(skew):
    return np.array(
        [
            0.5 * (skew[2, 1] - skew[1, 2]),
            0.5 * (skew[0, 2] - skew[2, 0]),
            0.5 * (skew[1, 0] - skew[0, 1]),
        ],
        dtype=np.float64,
    )


def _se3_vee(mat):
    theta = _so3_vee(mat[:3, :3])
    rho = mat[:3, 3]
    return np.concatenate([rho, theta])


def test_so3_batch_primitives_and_shapes():
    rng = np.random.default_rng(101)
    for shape in [(3,), (7, 3), (2, 4, 3), (0, 3)]:
        omega = rng.uniform(-1.2, 1.2, size=shape)
        q = lieflow.so3_exp(omega)
        assert q.shape == shape[:-1] + (4,)
        assert q.flags.c_contiguous

        if q.size > 0:
            norms = np.linalg.norm(q, axis=-1)
            np.testing.assert_allclose(norms, 1.0, atol=1e-14)

        omega_back = lieflow.so3_log(q)
        assert omega_back.shape == shape
        np.testing.assert_allclose(omega_back, omega, atol=1e-13)

        mats = lieflow.so3_to_matrix(q)
        assert mats.shape == shape[:-1] + (3, 3)
        if mats.size > 0:
            flat_m = mats.reshape(-1, 3, 3)
            eye = np.broadcast_to(np.eye(3), flat_m.shape)
            np.testing.assert_allclose(np.matmul(flat_m.transpose(0, 2, 1), flat_m), eye, atol=1e-13)
            np.testing.assert_allclose(np.linalg.det(flat_m), 1.0, atol=1e-13)

        delta = rng.uniform(-0.5, 0.5, size=shape)
        q_plus = lieflow.so3_rplus(q, delta)
        assert q_plus.shape == shape[:-1] + (4,)
        if q_plus.size > 0:
            m_plus = lieflow.so3_to_matrix(q_plus)
            m_delta = lieflow.so3_to_matrix(lieflow.so3_exp(delta))
            np.testing.assert_allclose(m_plus, np.matmul(mats, m_delta), atol=1e-13)


def test_se3_batch_primitives_and_shapes():
    rng = np.random.default_rng(202)
    for shape in [(6,), (5, 6), (2, 3, 6), (0, 6)]:
        xi = rng.uniform(-1.0, 1.0, size=shape)
        qt = lieflow.se3_exp(xi)
        assert qt.shape == shape[:-1] + (7,)
        assert qt.flags.c_contiguous

        xi_back = lieflow.se3_log(qt)
        assert xi_back.shape == shape
        np.testing.assert_allclose(xi_back, xi, atol=1e-13)

        mats = lieflow.se3_to_matrix(qt)
        assert mats.shape == shape[:-1] + (4, 4)
        if mats.size > 0:
            flat_m = mats.reshape(-1, 4, 4)
            np.testing.assert_allclose(flat_m[:, 3, :3], 0.0, atol=1e-15)
            np.testing.assert_allclose(flat_m[:, 3, 3], 1.0, atol=1e-15)

        delta = rng.uniform(-0.4, 0.4, size=shape)
        qt_plus = lieflow.se3_rplus(qt, delta)
        assert qt_plus.shape == shape[:-1] + (7,)
        if qt_plus.size > 0:
            m_plus = lieflow.se3_to_matrix(qt_plus)
            m_delta = lieflow.se3_to_matrix(lieflow.se3_exp(delta))
            np.testing.assert_allclose(m_plus, np.matmul(mats, m_delta), atol=1e-13)


def test_knot_builders():
    clamped = lieflow.uniform_clamped_knots(3, 7)
    assert clamped.shape == (11,)
    np.testing.assert_allclose(clamped[:4], 0.0)
    np.testing.assert_allclose(clamped[-4:], 1.0)
    np.testing.assert_allclose(clamped[4:7], [0.25, 0.5, 0.75])

    opened = lieflow.uniform_open_knots(3, 7, dt=0.5, t0=2.0)
    assert opened.shape == (11,)
    np.testing.assert_allclose(np.diff(opened), 0.5, atol=1e-15)
    assert opened[3] == pytest.approx(2.0)
    assert opened[7] == pytest.approx(4.0)


@pytest.mark.parametrize("degree", [2, 3, 4])
def test_so3_spline_jets_vs_fd_and_tangent_parity(degree):
    rng = np.random.default_rng(300 + degree)
    num_ctrl = degree + 4
    base_omega = rng.uniform(-0.8, 0.8, size=(num_ctrl, 3))
    base_ctrl = lieflow.so3_exp(base_omega)
    delta = rng.uniform(-0.25, 0.25, size=(num_ctrl, 3))
    ctrl = lieflow.so3_rplus(base_ctrl, delta)

    spline = SO3Spline.uniform_clamped(degree, ctrl)
    assert spline.degree == degree
    assert spline.num_control_poses == num_ctrl
    assert spline.domain == (0.0, 1.0)

    u = np.array([0.13, 0.37, 0.61, 0.84], dtype=np.float64)
    q, rot, vel, acc, jerk = spline.eval_jets(u, max_order=3)
    np.testing.assert_allclose(spline.eval(u), q, atol=1e-14)
    np.testing.assert_allclose(lieflow.so3_to_matrix(q), rot, atol=1e-14)

    rot_t, vel_t, acc_t, jerk_t = lieflow.eval_so3_jets_from_tangent(
        degree, spline.knots, base_ctrl, delta, u, 3
    )
    np.testing.assert_allclose(rot_t, rot, atol=1e-14)
    np.testing.assert_allclose(vel_t, vel, atol=1e-14)
    np.testing.assert_allclose(acc_t, acc, atol=1e-14)
    np.testing.assert_allclose(jerk_t, jerk, atol=1e-14)

    h = 1e-6
    _, rot_p, vel_p, acc_p, _ = spline.eval_jets(u + h, max_order=3)
    _, rot_m, vel_m, acc_m, _ = spline.eval_jets(u - h, max_order=3)
    for i in range(len(u)):
        dr_du = (rot_p[i] - rot_m[i]) / (2.0 * h)
        vel_fd = _so3_vee(rot[i].T @ dr_du)
        acc_fd = (vel_p[i] - vel_m[i]) / (2.0 * h)
        jerk_fd = (acc_p[i] - acc_m[i]) / (2.0 * h)
        np.testing.assert_allclose(vel[i], vel_fd, atol=1e-7, rtol=1e-6)
        np.testing.assert_allclose(acc[i], acc_fd, atol=1e-6, rtol=1e-5)
        np.testing.assert_allclose(jerk[i], jerk_fd, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("degree", [2, 3, 4])
def test_se3_spline_jets_vs_fd_and_tangent_parity(degree):
    rng = np.random.default_rng(400 + degree)
    num_ctrl = degree + 4
    base_xi = rng.uniform(-0.7, 0.7, size=(num_ctrl, 6))
    base_ctrl = lieflow.se3_exp(base_xi)
    delta = rng.uniform(-0.2, 0.2, size=(num_ctrl, 6))
    ctrl = lieflow.se3_rplus(base_ctrl, delta)

    spline = SE3Spline.uniform_open(degree, ctrl, dt=0.4, t0=1.0)
    lo, hi = spline.domain
    u = lo + np.array([0.09, 0.33, 0.57, 0.81, 0.93], dtype=np.float64) * (hi - lo)

    qt, rot, trans, vel, acc, jerk = spline.eval_jets(u, max_order=3)
    np.testing.assert_allclose(spline.eval(u), qt, atol=1e-14)

    rot_t, trans_t, vel_t, acc_t, jerk_t = lieflow.eval_se3_jets_from_tangent(
        degree, spline.knots, base_ctrl, delta, u, 3
    )
    np.testing.assert_allclose(rot_t, rot, atol=1e-14)
    np.testing.assert_allclose(trans_t, trans, atol=1e-14)
    np.testing.assert_allclose(vel_t, vel, atol=1e-14)
    np.testing.assert_allclose(acc_t, acc, atol=1e-14)
    np.testing.assert_allclose(jerk_t, jerk, atol=1e-14)

    h = 1e-6
    qt_p, _, _, vel_p, acc_p, _ = spline.eval_jets(u + h, max_order=3)
    qt_m, _, _, vel_m, acc_m, _ = spline.eval_jets(u - h, max_order=3)
    t_mats = lieflow.se3_to_matrix(qt)
    t_mats_p = lieflow.se3_to_matrix(qt_p)
    t_mats_m = lieflow.se3_to_matrix(qt_m)
    for i in range(len(u)):
        t_inv = np.linalg.inv(t_mats[i])
        dt_du = (t_mats_p[i] - t_mats_m[i]) / (2.0 * h)
        vel_fd = _se3_vee(t_inv @ dt_du)
        acc_fd = (vel_p[i] - vel_m[i]) / (2.0 * h)
        jerk_fd = (acc_p[i] - acc_m[i]) / (2.0 * h)
        np.testing.assert_allclose(vel[i], vel_fd, atol=1e-7, rtol=1e-6)
        np.testing.assert_allclose(acc[i], acc_fd, atol=1e-6, rtol=1e-5)
        np.testing.assert_allclose(jerk[i], jerk_fd, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("order", [0, 1, 2, 3])
def test_so3_csr_jacobian_vs_fd(order):
    rng = np.random.default_rng(500 + order)
    degree = 3
    num_ctrl = 7
    ctrl = lieflow.so3_exp(rng.uniform(-0.7, 0.7, size=(num_ctrl, 3)))
    spline = SO3Spline.uniform_clamped(degree, ctrl)
    u = np.array([0.11, 0.43, 0.79], dtype=np.float64)

    data, indices, indptr, nrows, ncols = spline.jet_jacobian_csr(u, order=order)
    assert (nrows, ncols) == (len(u) * 3, num_ctrl * 3)
    jac = _csr_to_dense(data, indices, indptr, nrows, ncols)

    h = 1e-6
    fd = np.zeros_like(jac)
    for ci in range(num_ctrl):
        for comp in range(3):
            step = np.zeros((num_ctrl, 3), dtype=np.float64)
            step[ci, comp] = h
            ctrl_p = lieflow.so3_rplus(ctrl, step)
            ctrl_m = lieflow.so3_rplus(ctrl, -step)
            sp_p = SO3Spline(degree, spline.knots, ctrl_p)
            sp_m = SO3Spline(degree, spline.knots, ctrl_m)
            qp, rp, vp, ap, jp = sp_p.eval_jets(u, max_order=order)
            qm, rm, vm, am, jm = sp_m.eval_jets(u, max_order=order)
            col = ci * 3 + comp
            for m_idx in range(len(u)):
                if order == 0:
                    rel_mat = rm[m_idx].T @ rp[m_idx]
                    diff_vec = _so3_vee(rel_mat) / (2.0 * h)
                elif order == 1:
                    diff_vec = (vp[m_idx] - vm[m_idx]) / (2.0 * h)
                elif order == 2:
                    diff_vec = (ap[m_idx] - am[m_idx]) / (2.0 * h)
                else:
                    diff_vec = (jp[m_idx] - jm[m_idx]) / (2.0 * h)
                fd[m_idx * 3 : (m_idx + 1) * 3, col] = diff_vec
    np.testing.assert_allclose(jac, fd, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("order", [0, 1, 2, 3])
def test_se3_csr_jacobian_vs_fd(order):
    rng = np.random.default_rng(600 + order)
    degree = 3
    num_ctrl = 7
    ctrl = lieflow.se3_exp(rng.uniform(-0.6, 0.6, size=(num_ctrl, 6)))
    spline = SE3Spline.uniform_clamped(degree, ctrl)
    u = np.array([0.14, 0.52, 0.87], dtype=np.float64)

    data, indices, indptr, nrows, ncols = spline.jet_jacobian_csr(u, order=order)
    assert (nrows, ncols) == (len(u) * 6, num_ctrl * 6)
    jac = _csr_to_dense(data, indices, indptr, nrows, ncols)

    h = 1e-6
    fd = np.zeros_like(jac)
    for ci in range(num_ctrl):
        for comp in range(6):
            step = np.zeros((num_ctrl, 6), dtype=np.float64)
            step[ci, comp] = h
            ctrl_p = lieflow.se3_rplus(ctrl, step)
            ctrl_m = lieflow.se3_rplus(ctrl, -step)
            sp_p = SE3Spline(degree, spline.knots, ctrl_p)
            sp_m = SE3Spline(degree, spline.knots, ctrl_m)
            qtp, _, _, vp, ap, jp = sp_p.eval_jets(u, max_order=order)
            qtm, _, _, vm, am, jm = sp_m.eval_jets(u, max_order=order)
            mp = lieflow.se3_to_matrix(qtp)
            mm = lieflow.se3_to_matrix(qtm)
            col = ci * 6 + comp
            for m_idx in range(len(u)):
                if order == 0:
                    rel = np.linalg.inv(mm[m_idx]) @ mp[m_idx]
                    diff_vec = _se3_vee(rel - np.eye(4)) / (2.0 * h)
                elif order == 1:
                    diff_vec = (vp[m_idx] - vm[m_idx]) / (2.0 * h)
                elif order == 2:
                    diff_vec = (ap[m_idx] - am[m_idx]) / (2.0 * h)
                else:
                    diff_vec = (jp[m_idx] - jm[m_idx]) / (2.0 * h)
                fd[m_idx * 6 : (m_idx + 1) * 6, col] = diff_vec
    np.testing.assert_allclose(jac, fd, atol=1e-6, rtol=1e-5)


def test_exception_hierarchy_and_fortran_rejection():
    assert issubclass(LieError, ValueError)
    assert issubclass(DomainError, LieError)
    assert issubclass(SingularityError, LieError)
    assert issubclass(NumericalOverflowError, LieError)
    assert issubclass(BasisError, LieError)

    with pytest.raises(DomainError):
        _core.so3_exp(np.array([[np.nan, 0.0, 0.0]], dtype=np.float64))

    with pytest.raises(DomainError):
        _core.so3_log(np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float64))

    with pytest.raises(BasisError):
        _core.uniform_clamped_knots(0, 4)

    ctrl = lieflow.so3_exp(np.array([[0.0, 0.0, 0.0], [0.2, 0.1, 0.0], [0.4, 0.2, 0.1], [0.6, 0.3, 0.2]]))
    knots = _core.uniform_clamped_knots(3, 4)
    with pytest.raises(DomainError):
        _core.eval_so3_jets(3, knots, ctrl, np.array([1.5], dtype=np.float64), 1)

    with pytest.raises(BasisError):
        _core.eval_so3_jets(3, knots, ctrl, np.array([0.5], dtype=np.float64), 4)

    tiny_knots = np.array([0.0, 0.0, 0.0, 0.0, 1e-120, 1e-120, 1e-120, 1e-120], dtype=np.float64)
    with pytest.raises(NumericalOverflowError):
        _core.eval_so3_jets(3, tiny_knots, ctrl, np.array([0.5e-120], dtype=np.float64), 3)

    fortran_omega = np.asfortranarray(np.ones((4, 3), dtype=np.float64))
    assert not fortran_omega.flags.c_contiguous
    with pytest.raises(DomainError):
        _core.so3_exp(fortran_omega)

    fortran_ctrl = np.asfortranarray(ctrl)
    assert not fortran_ctrl.flags.c_contiguous
    with pytest.raises(DomainError):
        _core.eval_so3_jets(3, knots, fortran_ctrl, np.array([0.5], dtype=np.float64), 1)

    strided_params = np.linspace(0.0, 1.0, 10, dtype=np.float64)[::2]
    assert not strided_params.flags.c_contiguous
    with pytest.raises(DomainError):
        _core.eval_so3_jets(3, knots, ctrl, strided_params, 1)


def test_uniform_open_knots_bounds_and_spline_immutability():
    with pytest.raises(LieError):
        _core.uniform_open_knots(1, 2**61, 0.1, 0.0)
    with pytest.raises(LieError):
        _core.uniform_open_knots(3, 10**14, 0.1, 0.0)

    with pytest.raises(DomainError):
        SO3Spline.uniform_clamped(3, np.zeros(4, dtype=np.float64))
    with pytest.raises(DomainError):
        SO3Spline.uniform_open(3, np.zeros(4, dtype=np.float64))
    with pytest.raises(DomainError):
        SE3Spline.uniform_clamped(3, np.zeros(7, dtype=np.float64))
    with pytest.raises(DomainError):
        SE3Spline.uniform_open(3, np.zeros(7, dtype=np.float64))

    ctrl_so3 = lieflow.so3_exp(
        np.array([[0.0, 0.0, 0.0], [0.2, 0.1, 0.0], [0.4, 0.2, 0.1], [0.6, 0.3, 0.2]])
    )
    knots = _core.uniform_clamped_knots(3, 4)
    sp_so3 = SO3Spline(3, knots, ctrl_so3)
    knots[0] = -99.0
    ctrl_so3[0, 0] = 0.0
    assert sp_so3.knots[0] == 0.0
    assert sp_so3.domain == (0.0, 1.0)
    assert not sp_so3.knots.flags.writeable
    assert not sp_so3.control_poses.flags.writeable
    with pytest.raises(ValueError):
        sp_so3.knots[0] = 5.0

    ctrl_se3 = lieflow.se3_exp(
        np.array(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.2, 0.0, 0.0, 0.2, 0.1, 0.0],
                [0.4, 0.1, 0.0, 0.4, 0.2, 0.1],
                [0.6, 0.2, 0.1, 0.6, 0.3, 0.2],
            ]
        )
    )
    knots_se3 = _core.uniform_clamped_knots(3, 4)
    sp_se3 = SE3Spline(3, knots_se3, ctrl_se3)
    assert not sp_se3.knots.flags.writeable
    assert not sp_se3.control_poses.flags.writeable


def test_jvp_empty_params_validation_and_vjp_jvp_overflow():
    degree = 3
    num_ctrl = 4
    knots = _core.uniform_clamped_knots(degree, num_ctrl)
    empty_u = np.empty(0, dtype=np.float64)

    base_so3 = lieflow.so3_exp(
        np.array([[0.0, 0.0, 0.0], [0.2, 0.1, 0.0], [0.4, -0.2, 0.1], [0.6, 0.3, -0.1]])
    )
    delta_so3 = np.array(
        [[0.2, -0.3, 0.4], [-0.1, 0.25, 0.15], [0.3, 0.1, -0.2], [-0.2, 0.15, 0.35]],
        dtype=np.float64,
    )
    nan_d_so3 = np.zeros((num_ctrl, 3), dtype=np.float64)
    nan_d_so3[1, 2] = np.nan

    with pytest.raises(BasisError):
        _core.jvp_so3_jets_from_tangent(degree, knots, base_so3, delta_so3, empty_u, 4)
    with pytest.raises(DomainError):
        _core.jvp_so3_jets_from_tangent(
            degree, knots, base_so3, delta_so3, empty_u, 1, d_delta_ctrl=nan_d_so3
        )

    base_se3 = lieflow.se3_exp(
        np.array(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.3, -0.1, 0.2, 0.2, 0.1, 0.0],
                [0.6, 0.2, -0.1, 0.4, -0.2, 0.1],
                [0.9, 0.0, 0.4, 0.6, 0.3, -0.1],
            ]
        )
    )
    delta_se3 = np.array(
        [
            [0.1, 0.2, -0.1, 0.2, -0.3, 0.4],
            [-0.2, 0.1, 0.3, -0.1, 0.25, 0.15],
            [0.2, -0.15, 0.1, 0.3, 0.1, -0.2],
            [-0.1, 0.3, -0.2, -0.2, 0.15, 0.35],
        ],
        dtype=np.float64,
    )
    nan_d_se3 = np.zeros((num_ctrl, 6), dtype=np.float64)
    nan_d_se3[2, 4] = np.nan

    with pytest.raises(BasisError):
        _core.jvp_se3_jets_from_tangent(degree, knots, base_se3, delta_se3, empty_u, 4)
    with pytest.raises(DomainError):
        _core.jvp_se3_jets_from_tangent(
            degree, knots, base_se3, delta_se3, empty_u, 1, d_delta_ctrl=nan_d_se3
        )

    u_single = np.array([0.45], dtype=np.float64)
    huge_vel_so3 = np.array([[1.5e308, 1.5e308, 1.5e308]], dtype=np.float64)
    with pytest.raises(NumericalOverflowError):
        _core.vjp_so3_jets_from_tangent(
            degree, knots, base_so3, delta_so3, u_single, 1, bar_vel=huge_vel_so3
        )

    huge_vel_se3 = np.full((1, 6), 1.5e308, dtype=np.float64)
    with pytest.raises(NumericalOverflowError):
        _core.vjp_se3_jets_from_tangent(
            degree, knots, base_se3, delta_se3, u_single, 1, bar_vel=huge_vel_se3
        )

    huge_d_so3 = np.full((num_ctrl, 3), 1.5e308, dtype=np.float64)
    with pytest.raises(NumericalOverflowError):
        _core.jvp_so3_jets_from_tangent(
            degree, knots, base_so3, delta_so3, u_single, 1, d_delta_ctrl=huge_d_so3
        )

    huge_d_se3 = np.full((num_ctrl, 6), 1.5e308, dtype=np.float64)
    with pytest.raises(NumericalOverflowError):
        _core.jvp_se3_jets_from_tangent(
            degree, knots, base_se3, delta_se3, u_single, 1, d_delta_ctrl=huge_d_se3
        )
