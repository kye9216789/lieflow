#![forbid(unsafe_code)]

mod convert;

use convert::{
    as_c_slice_1d, as_c_slice_2d, as_c_slice_3d, as_c_slice_dyn_last, basis_err_to_py, domain_err,
    lie_err_to_py, mat_mul_vec, mat_transpose_mul_vec, parse_se3_slice, parse_so3_slice,
    register_exceptions, retract_se3_ctrl, retract_so3_ctrl, rot_cotangent_to_body, rot_jvp_flat,
    vec_to_pyarray1, vec_to_pyarray2, vec_to_pyarray3, vec_to_pyarray_dyn, write_mat3_flat,
};
use lieflow_core::{
    LieError as CoreLieError, SE3Jet, SE3JetCotangent, SE3Spline, SO3Jet, SO3JetCotangent,
    SO3Spline, Side, SE3, SO3,
};
use numpy::{
    PyArray1, PyArray2, PyArray3, PyArrayDyn, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyReadonlyArrayDyn,
};
use pyo3::prelude::*;
use rtgeomdl_basis::knot::{generate_uniform, validate_knot_domain};

type SO3JetsOut<'py> = (
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray3<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
);

type SE3JetsOut<'py> = (
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray3<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
);

type SO3TangentJetsOut<'py> = (
    Bound<'py, PyArray3<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
);

type SE3TangentJetsOut<'py> = (
    Bound<'py, PyArray3<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
);

type VjpOut<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>);

type CsrOut<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    usize,
    usize,
);

struct SO3JetsBuffers {
    q: Vec<f64>,
    rot: Vec<f64>,
    vel: Vec<f64>,
    acc: Vec<f64>,
    jerk: Vec<f64>,
}

struct SE3JetsBuffers {
    qt: Vec<f64>,
    rot: Vec<f64>,
    trans: Vec<f64>,
    vel: Vec<f64>,
    acc: Vec<f64>,
    jerk: Vec<f64>,
}

struct SO3TangentBuffers {
    rot: Vec<f64>,
    vel: Vec<f64>,
    acc: Vec<f64>,
    jerk: Vec<f64>,
}

struct SE3TangentBuffers {
    rot: Vec<f64>,
    trans: Vec<f64>,
    vel: Vec<f64>,
    acc: Vec<f64>,
    jerk: Vec<f64>,
}

#[pyfunction]
fn so3_exp<'py>(
    py: Python<'py>,
    omega: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let (mut shape, slice) = as_c_slice_dyn_last(&omega, 3, "omega")?;
    let out = py
        .detach(|| -> Result<Vec<f64>, CoreLieError> {
            let mut buf = Vec::with_capacity((slice.len() / 3) * 4);
            for c in slice.chunks_exact(3) {
                let q = SO3::exp(&[c[0], c[1], c[2]])?.quaternion();
                buf.extend_from_slice(&q);
            }
            Ok(buf)
        })
        .map_err(lie_err_to_py)?;
    shape.push(4);
    vec_to_pyarray_dyn(py, out, &shape)
}

#[pyfunction]
fn so3_log<'py>(
    py: Python<'py>,
    q: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let (mut shape, slice) = as_c_slice_dyn_last(&q, 4, "q")?;
    let out = py
        .detach(|| -> Result<Vec<f64>, CoreLieError> {
            let mut buf = Vec::with_capacity((slice.len() / 4) * 3);
            for c in slice.chunks_exact(4) {
                let r = SO3::from_quaternion(c[0], c[1], c[2], c[3])?;
                buf.extend_from_slice(&r.log());
            }
            Ok(buf)
        })
        .map_err(lie_err_to_py)?;
    shape.push(3);
    vec_to_pyarray_dyn(py, out, &shape)
}

#[pyfunction]
fn so3_to_matrix<'py>(
    py: Python<'py>,
    q: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let (mut shape, slice) = as_c_slice_dyn_last(&q, 4, "q")?;
    let out = py
        .detach(|| -> Result<Vec<f64>, CoreLieError> {
            let count = slice.len() / 4;
            let mut buf = vec![0.0; count * 9];
            for (idx, c) in slice.chunks_exact(4).enumerate() {
                let r = SO3::from_quaternion(c[0], c[1], c[2], c[3])?;
                write_mat3_flat(&r.to_matrix(), &mut buf[idx * 9..(idx + 1) * 9]);
            }
            Ok(buf)
        })
        .map_err(lie_err_to_py)?;
    shape.push(3);
    shape.push(3);
    vec_to_pyarray_dyn(py, out, &shape)
}

#[pyfunction]
fn so3_rplus<'py>(
    py: Python<'py>,
    q: PyReadonlyArrayDyn<'py, f64>,
    delta: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let (mut shape_q, q_slice) = as_c_slice_dyn_last(&q, 4, "q")?;
    let (shape_d, d_slice) = as_c_slice_dyn_last(&delta, 3, "delta")?;
    if shape_q != shape_d {
        return Err(domain_err(format!(
            "leading batch shapes must match: q has {shape_q:?}, delta has {shape_d:?}"
        )));
    }
    let out = py
        .detach(|| -> Result<Vec<f64>, CoreLieError> {
            let mut buf = Vec::with_capacity(q_slice.len());
            for (qc, dc) in q_slice.chunks_exact(4).zip(d_slice.chunks_exact(3)) {
                let r = SO3::from_quaternion(qc[0], qc[1], qc[2], qc[3])?;
                let res = r.rplus(&[dc[0], dc[1], dc[2]])?;
                buf.extend_from_slice(&res.quaternion());
            }
            Ok(buf)
        })
        .map_err(lie_err_to_py)?;
    shape_q.push(4);
    vec_to_pyarray_dyn(py, out, &shape_q)
}

#[pyfunction]
fn se3_exp<'py>(
    py: Python<'py>,
    xi: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let (mut shape, slice) = as_c_slice_dyn_last(&xi, 6, "xi")?;
    let out = py
        .detach(|| -> Result<Vec<f64>, CoreLieError> {
            let mut buf = Vec::with_capacity((slice.len() / 6) * 7);
            for c in slice.chunks_exact(6) {
                let t = SE3::exp(&[c[0], c[1], c[2], c[3], c[4], c[5]])?;
                buf.extend_from_slice(&t.rotation().quaternion());
                buf.extend_from_slice(&t.translation());
            }
            Ok(buf)
        })
        .map_err(lie_err_to_py)?;
    shape.push(7);
    vec_to_pyarray_dyn(py, out, &shape)
}

#[pyfunction]
fn se3_log<'py>(
    py: Python<'py>,
    qt: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let (mut shape, slice) = as_c_slice_dyn_last(&qt, 7, "qt")?;
    let out = py
        .detach(|| -> Result<Vec<f64>, CoreLieError> {
            let mut buf = Vec::with_capacity((slice.len() / 7) * 6);
            for c in slice.chunks_exact(7) {
                let r = SO3::from_quaternion(c[0], c[1], c[2], c[3])?;
                let t = SE3::from_rot_trans(r, [c[4], c[5], c[6]])?;
                buf.extend_from_slice(&t.log()?);
            }
            Ok(buf)
        })
        .map_err(lie_err_to_py)?;
    shape.push(6);
    vec_to_pyarray_dyn(py, out, &shape)
}

#[pyfunction]
fn se3_to_matrix<'py>(
    py: Python<'py>,
    qt: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let (mut shape, slice) = as_c_slice_dyn_last(&qt, 7, "qt")?;
    let out = py
        .detach(|| -> Result<Vec<f64>, CoreLieError> {
            let count = slice.len() / 7;
            let mut buf = Vec::with_capacity(count * 16);
            for c in slice.chunks_exact(7) {
                let r = SO3::from_quaternion(c[0], c[1], c[2], c[3])?;
                let t = SE3::from_rot_trans(r, [c[4], c[5], c[6]])?;
                let mat = t.to_matrix();
                for row in &mat {
                    buf.extend_from_slice(row);
                }
            }
            Ok(buf)
        })
        .map_err(lie_err_to_py)?;
    shape.push(4);
    shape.push(4);
    vec_to_pyarray_dyn(py, out, &shape)
}

#[pyfunction]
fn se3_rplus<'py>(
    py: Python<'py>,
    qt: PyReadonlyArrayDyn<'py, f64>,
    delta: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let (mut shape_qt, qt_slice) = as_c_slice_dyn_last(&qt, 7, "qt")?;
    let (shape_d, d_slice) = as_c_slice_dyn_last(&delta, 6, "delta")?;
    if shape_qt != shape_d {
        return Err(domain_err(format!(
            "leading batch shapes must match: qt has {shape_qt:?}, delta has {shape_d:?}"
        )));
    }
    let out = py
        .detach(|| -> Result<Vec<f64>, CoreLieError> {
            let mut buf = Vec::with_capacity(qt_slice.len());
            for (qc, dc) in qt_slice.chunks_exact(7).zip(d_slice.chunks_exact(6)) {
                let r = SO3::from_quaternion(qc[0], qc[1], qc[2], qc[3])?;
                let t = SE3::from_rot_trans(r, [qc[4], qc[5], qc[6]])?;
                let res = t.rplus(&[dc[0], dc[1], dc[2], dc[3], dc[4], dc[5]])?;
                buf.extend_from_slice(&res.rotation().quaternion());
                buf.extend_from_slice(&res.translation());
            }
            Ok(buf)
        })
        .map_err(lie_err_to_py)?;
    shape_qt.push(7);
    vec_to_pyarray_dyn(py, out, &shape_qt)
}

#[pyfunction]
fn uniform_clamped_knots<'py>(
    py: Python<'py>,
    degree: usize,
    num_ctrl: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let knots = generate_uniform(degree, num_ctrl).map_err(basis_err_to_py)?;
    Ok(vec_to_pyarray1(py, knots))
}

#[pyfunction]
#[pyo3(signature = (degree, num_ctrl, dt=1.0, t0=0.0))]
fn uniform_open_knots<'py>(
    py: Python<'py>,
    degree: usize,
    num_ctrl: usize,
    dt: f64,
    t0: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    if degree == 0 {
        return Err(lie_err_to_py(CoreLieError::InvalidDegree { degree }));
    }
    let min_required = degree
        .checked_add(1)
        .ok_or_else(|| lie_err_to_py(CoreLieError::InvalidDegree { degree }))?;
    if num_ctrl < min_required {
        return Err(lie_err_to_py(CoreLieError::InsufficientControlPoses {
            min_required,
            actual: num_ctrl,
        }));
    }
    if !dt.is_finite() || !t0.is_finite() {
        return Err(lie_err_to_py(CoreLieError::NonFiniteInput));
    }
    if dt <= 0.0 {
        return Err(lie_err_to_py(CoreLieError::InvalidKnotVector));
    }
    let knot_len = num_ctrl
        .checked_add(degree)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| lie_err_to_py(CoreLieError::InvalidDegree { degree }))?;
    let mut knots = Vec::with_capacity(knot_len);
    for i in 0..knot_len {
        let val = t0 + ((i as f64) - (degree as f64)) * dt;
        if !val.is_finite() {
            return Err(lie_err_to_py(CoreLieError::NonFiniteInput));
        }
        if i > 0 && val <= knots[i - 1] {
            return Err(lie_err_to_py(CoreLieError::InvalidKnotVector));
        }
        knots.push(val);
    }
    validate_knot_domain(&knots, degree, num_ctrl)
        .map_err(|_| lie_err_to_py(CoreLieError::InvalidKnotVector))?;
    Ok(vec_to_pyarray1(py, knots))
}

#[pyfunction]
fn eval_so3_jets<'py>(
    py: Python<'py>,
    degree: usize,
    knots: PyReadonlyArray1<'py, f64>,
    ctrl_q: PyReadonlyArray2<'py, f64>,
    params: PyReadonlyArray1<'py, f64>,
    max_order: usize,
) -> PyResult<SO3JetsOut<'py>> {
    let knots_slice = as_c_slice_1d(&knots, "knots")?;
    let (_n_ctrl, ctrl_slice) = as_c_slice_2d(&ctrl_q, 4, "ctrl_q")?;
    let params_slice = as_c_slice_1d(&params, "params")?;
    let m = params_slice.len();

    let out = py
        .detach(|| -> Result<SO3JetsBuffers, CoreLieError> {
            let poses = parse_so3_slice(ctrl_slice)?;
            let spline = SO3Spline::new(degree, knots_slice.to_vec(), poses)?;
            let mut jets = vec![
                SO3Jet {
                    pose: SO3::identity(),
                    vel: [0.0; 3],
                    acc: [0.0; 3],
                    jerk: [0.0; 3],
                };
                m
            ];
            spline.eval_jets_batch_into(params_slice, max_order, &mut jets)?;
            let mut q = Vec::with_capacity(m * 4);
            let mut rot = vec![0.0; m * 9];
            let mut vel = Vec::with_capacity(m * 3);
            let mut acc = Vec::with_capacity(m * 3);
            let mut jerk = Vec::with_capacity(m * 3);
            for (i, jet) in jets.iter().enumerate() {
                q.extend_from_slice(&jet.pose.quaternion());
                write_mat3_flat(&jet.pose.to_matrix(), &mut rot[i * 9..(i + 1) * 9]);
                vel.extend_from_slice(&jet.vel);
                acc.extend_from_slice(&jet.acc);
                jerk.extend_from_slice(&jet.jerk);
            }
            Ok(SO3JetsBuffers {
                q,
                rot,
                vel,
                acc,
                jerk,
            })
        })
        .map_err(lie_err_to_py)?;

    Ok((
        vec_to_pyarray2(py, out.q, m, 4)?,
        vec_to_pyarray3(py, out.rot, m, 3, 3)?,
        vec_to_pyarray2(py, out.vel, m, 3)?,
        vec_to_pyarray2(py, out.acc, m, 3)?,
        vec_to_pyarray2(py, out.jerk, m, 3)?,
    ))
}

#[pyfunction]
fn eval_se3_jets<'py>(
    py: Python<'py>,
    degree: usize,
    knots: PyReadonlyArray1<'py, f64>,
    ctrl_qt: PyReadonlyArray2<'py, f64>,
    params: PyReadonlyArray1<'py, f64>,
    max_order: usize,
) -> PyResult<SE3JetsOut<'py>> {
    let knots_slice = as_c_slice_1d(&knots, "knots")?;
    let (_n_ctrl, ctrl_slice) = as_c_slice_2d(&ctrl_qt, 7, "ctrl_qt")?;
    let params_slice = as_c_slice_1d(&params, "params")?;
    let m = params_slice.len();

    let out = py
        .detach(|| -> Result<SE3JetsBuffers, CoreLieError> {
            let poses = parse_se3_slice(ctrl_slice)?;
            let spline = SE3Spline::new(degree, knots_slice.to_vec(), poses)?;
            let mut jets = vec![
                SE3Jet {
                    pose: SE3::identity(),
                    vel: [0.0; 6],
                    acc: [0.0; 6],
                    jerk: [0.0; 6],
                };
                m
            ];
            spline.eval_jets_batch_into(params_slice, max_order, &mut jets)?;
            let mut qt = Vec::with_capacity(m * 7);
            let mut rot = vec![0.0; m * 9];
            let mut trans = Vec::with_capacity(m * 3);
            let mut vel = Vec::with_capacity(m * 6);
            let mut acc = Vec::with_capacity(m * 6);
            let mut jerk = Vec::with_capacity(m * 6);
            for (i, jet) in jets.iter().enumerate() {
                let r = jet.pose.rotation();
                let t = jet.pose.translation();
                qt.extend_from_slice(&r.quaternion());
                qt.extend_from_slice(&t);
                write_mat3_flat(&r.to_matrix(), &mut rot[i * 9..(i + 1) * 9]);
                trans.extend_from_slice(&t);
                vel.extend_from_slice(&jet.vel);
                acc.extend_from_slice(&jet.acc);
                jerk.extend_from_slice(&jet.jerk);
            }
            Ok(SE3JetsBuffers {
                qt,
                rot,
                trans,
                vel,
                acc,
                jerk,
            })
        })
        .map_err(lie_err_to_py)?;

    Ok((
        vec_to_pyarray2(py, out.qt, m, 7)?,
        vec_to_pyarray3(py, out.rot, m, 3, 3)?,
        vec_to_pyarray2(py, out.trans, m, 3)?,
        vec_to_pyarray2(py, out.vel, m, 6)?,
        vec_to_pyarray2(py, out.acc, m, 6)?,
        vec_to_pyarray2(py, out.jerk, m, 6)?,
    ))
}

#[pyfunction]
fn eval_so3_jets_from_tangent<'py>(
    py: Python<'py>,
    degree: usize,
    knots: PyReadonlyArray1<'py, f64>,
    base_ctrl_q: PyReadonlyArray2<'py, f64>,
    delta_ctrl: PyReadonlyArray2<'py, f64>,
    params: PyReadonlyArray1<'py, f64>,
    max_order: usize,
) -> PyResult<SO3TangentJetsOut<'py>> {
    let knots_slice = as_c_slice_1d(&knots, "knots")?;
    let (n_base, base_slice) = as_c_slice_2d(&base_ctrl_q, 4, "base_ctrl_q")?;
    let (n_delta, delta_slice) = as_c_slice_2d(&delta_ctrl, 3, "delta_ctrl")?;
    if n_base != n_delta {
        return Err(domain_err(format!(
            "base_ctrl_q and delta_ctrl must have matching lengths: {n_base} vs {n_delta}"
        )));
    }
    let params_slice = as_c_slice_1d(&params, "params")?;
    let m = params_slice.len();

    let out = py
        .detach(|| -> Result<SO3TangentBuffers, CoreLieError> {
            let poses = retract_so3_ctrl(base_slice, delta_slice)?;
            let spline = SO3Spline::new(degree, knots_slice.to_vec(), poses)?;
            let mut jets = vec![
                SO3Jet {
                    pose: SO3::identity(),
                    vel: [0.0; 3],
                    acc: [0.0; 3],
                    jerk: [0.0; 3],
                };
                m
            ];
            spline.eval_jets_batch_into(params_slice, max_order, &mut jets)?;
            let mut rot = vec![0.0; m * 9];
            let mut vel = Vec::with_capacity(m * 3);
            let mut acc = Vec::with_capacity(m * 3);
            let mut jerk = Vec::with_capacity(m * 3);
            for (i, jet) in jets.iter().enumerate() {
                write_mat3_flat(&jet.pose.to_matrix(), &mut rot[i * 9..(i + 1) * 9]);
                vel.extend_from_slice(&jet.vel);
                acc.extend_from_slice(&jet.acc);
                jerk.extend_from_slice(&jet.jerk);
            }
            Ok(SO3TangentBuffers {
                rot,
                vel,
                acc,
                jerk,
            })
        })
        .map_err(lie_err_to_py)?;

    Ok((
        vec_to_pyarray3(py, out.rot, m, 3, 3)?,
        vec_to_pyarray2(py, out.vel, m, 3)?,
        vec_to_pyarray2(py, out.acc, m, 3)?,
        vec_to_pyarray2(py, out.jerk, m, 3)?,
    ))
}

#[pyfunction]
fn eval_se3_jets_from_tangent<'py>(
    py: Python<'py>,
    degree: usize,
    knots: PyReadonlyArray1<'py, f64>,
    base_ctrl_qt: PyReadonlyArray2<'py, f64>,
    delta_ctrl: PyReadonlyArray2<'py, f64>,
    params: PyReadonlyArray1<'py, f64>,
    max_order: usize,
) -> PyResult<SE3TangentJetsOut<'py>> {
    let knots_slice = as_c_slice_1d(&knots, "knots")?;
    let (n_base, base_slice) = as_c_slice_2d(&base_ctrl_qt, 7, "base_ctrl_qt")?;
    let (n_delta, delta_slice) = as_c_slice_2d(&delta_ctrl, 6, "delta_ctrl")?;
    if n_base != n_delta {
        return Err(domain_err(format!(
            "base_ctrl_qt and delta_ctrl must have matching lengths: {n_base} vs {n_delta}"
        )));
    }
    let params_slice = as_c_slice_1d(&params, "params")?;
    let m = params_slice.len();

    let out = py
        .detach(|| -> Result<SE3TangentBuffers, CoreLieError> {
            let poses = retract_se3_ctrl(base_slice, delta_slice)?;
            let spline = SE3Spline::new(degree, knots_slice.to_vec(), poses)?;
            let mut jets = vec![
                SE3Jet {
                    pose: SE3::identity(),
                    vel: [0.0; 6],
                    acc: [0.0; 6],
                    jerk: [0.0; 6],
                };
                m
            ];
            spline.eval_jets_batch_into(params_slice, max_order, &mut jets)?;
            let mut rot = vec![0.0; m * 9];
            let mut trans = Vec::with_capacity(m * 3);
            let mut vel = Vec::with_capacity(m * 6);
            let mut acc = Vec::with_capacity(m * 6);
            let mut jerk = Vec::with_capacity(m * 6);
            for (i, jet) in jets.iter().enumerate() {
                write_mat3_flat(
                    &jet.pose.rotation().to_matrix(),
                    &mut rot[i * 9..(i + 1) * 9],
                );
                trans.extend_from_slice(&jet.pose.translation());
                vel.extend_from_slice(&jet.vel);
                acc.extend_from_slice(&jet.acc);
                jerk.extend_from_slice(&jet.jerk);
            }
            Ok(SE3TangentBuffers {
                rot,
                trans,
                vel,
                acc,
                jerk,
            })
        })
        .map_err(lie_err_to_py)?;

    Ok((
        vec_to_pyarray3(py, out.rot, m, 3, 3)?,
        vec_to_pyarray2(py, out.trans, m, 3)?,
        vec_to_pyarray2(py, out.vel, m, 6)?,
        vec_to_pyarray2(py, out.acc, m, 6)?,
        vec_to_pyarray2(py, out.jerk, m, 6)?,
    ))
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (degree, knots, base_ctrl_q, delta_ctrl, params, max_order, bar_rot=None, bar_vel=None, bar_acc=None, bar_jerk=None))]
fn vjp_so3_jets_from_tangent<'py>(
    py: Python<'py>,
    degree: usize,
    knots: PyReadonlyArray1<'py, f64>,
    base_ctrl_q: PyReadonlyArray2<'py, f64>,
    delta_ctrl: PyReadonlyArray2<'py, f64>,
    params: PyReadonlyArray1<'py, f64>,
    max_order: usize,
    bar_rot: Option<PyReadonlyArray3<'py, f64>>,
    bar_vel: Option<PyReadonlyArray2<'py, f64>>,
    bar_acc: Option<PyReadonlyArray2<'py, f64>>,
    bar_jerk: Option<PyReadonlyArray2<'py, f64>>,
) -> PyResult<VjpOut<'py>> {
    let knots_slice = as_c_slice_1d(&knots, "knots")?;
    let (n_ctrl, base_slice) = as_c_slice_2d(&base_ctrl_q, 4, "base_ctrl_q")?;
    let (n_delta, delta_slice) = as_c_slice_2d(&delta_ctrl, 3, "delta_ctrl")?;
    if n_ctrl != n_delta {
        return Err(domain_err(format!(
            "base_ctrl_q and delta_ctrl must have matching lengths: {n_ctrl} vs {n_delta}"
        )));
    }
    let params_slice = as_c_slice_1d(&params, "params")?;
    let m = params_slice.len();

    let bar_rot_slice = match bar_rot.as_ref() {
        Some(arr) => {
            let (rows, s) = as_c_slice_3d(arr, 3, 3, "bar_rot")?;
            if rows != m {
                return Err(domain_err(format!(
                    "bar_rot length {rows} must match params length {m}"
                )));
            }
            Some(s)
        }
        None => None,
    };
    let bar_vel_slice = match bar_vel.as_ref() {
        Some(arr) => {
            let (rows, s) = as_c_slice_2d(arr, 3, "bar_vel")?;
            if rows != m {
                return Err(domain_err(format!(
                    "bar_vel length {rows} must match params length {m}"
                )));
            }
            Some(s)
        }
        None => None,
    };
    let bar_acc_slice = match bar_acc.as_ref() {
        Some(arr) => {
            let (rows, s) = as_c_slice_2d(arr, 3, "bar_acc")?;
            if rows != m {
                return Err(domain_err(format!(
                    "bar_acc length {rows} must match params length {m}"
                )));
            }
            Some(s)
        }
        None => None,
    };
    let bar_jerk_slice = match bar_jerk.as_ref() {
        Some(arr) => {
            let (rows, s) = as_c_slice_2d(arr, 3, "bar_jerk")?;
            if rows != m {
                return Err(domain_err(format!(
                    "bar_jerk length {rows} must match params length {m}"
                )));
            }
            Some(s)
        }
        None => None,
    };

    let (bar_delta_flat, bar_params) = py
        .detach(|| -> Result<(Vec<f64>, Vec<f64>), CoreLieError> {
            let poses = retract_so3_ctrl(base_slice, delta_slice)?;
            let spline = SO3Spline::new(degree, knots_slice.to_vec(), poses)?;
            let mut eval_poses = if bar_rot_slice.is_some() {
                let mut p = vec![SO3::identity(); m];
                spline.eval_batch_into(params_slice, &mut p)?;
                p
            } else {
                Vec::new()
            };

            let mut cotangents = Vec::with_capacity(m);
            for i in 0..m {
                let pose_cot = match bar_rot_slice {
                    Some(br) => {
                        let r = eval_poses[i].to_matrix();
                        rot_cotangent_to_body(&r, &br[i * 9..(i + 1) * 9])
                    }
                    None => [0.0; 3],
                };
                let vel_cot = match bar_vel_slice {
                    Some(bv) => [bv[i * 3], bv[i * 3 + 1], bv[i * 3 + 2]],
                    None => [0.0; 3],
                };
                let acc_cot = match bar_acc_slice {
                    Some(ba) => [ba[i * 3], ba[i * 3 + 1], ba[i * 3 + 2]],
                    None => [0.0; 3],
                };
                let jerk_cot = match bar_jerk_slice {
                    Some(bj) => [bj[i * 3], bj[i * 3 + 1], bj[i * 3 + 2]],
                    None => [0.0; 3],
                };
                cotangents.push(SO3JetCotangent {
                    pose: pose_cot,
                    vel: vel_cot,
                    acc: acc_cot,
                    jerk: jerk_cot,
                });
            }
            eval_poses.clear();

            let mut bar_eta_ctrl = vec![[0.0; 3]; n_ctrl];
            let mut bar_params = vec![0.0; m];
            spline.vjp_jets_batch_into(
                params_slice,
                max_order,
                &cotangents,
                &mut bar_eta_ctrl,
                &mut bar_params,
            )?;

            let mut bar_delta_flat = Vec::with_capacity(n_ctrl * 3);
            for (d_chunk, bar_eta) in delta_slice.chunks_exact(3).zip(bar_eta_ctrl.iter()) {
                let jr = SO3::right_jacobian(&[d_chunk[0], d_chunk[1], d_chunk[2]])?;
                let bar_delta = mat_transpose_mul_vec(&jr, bar_eta);
                bar_delta_flat.extend_from_slice(&bar_delta);
            }
            Ok((bar_delta_flat, bar_params))
        })
        .map_err(lie_err_to_py)?;

    Ok((
        vec_to_pyarray2(py, bar_delta_flat, n_ctrl, 3)?,
        vec_to_pyarray1(py, bar_params),
    ))
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (degree, knots, base_ctrl_qt, delta_ctrl, params, max_order, bar_rot=None, bar_trans=None, bar_vel=None, bar_acc=None, bar_jerk=None))]
fn vjp_se3_jets_from_tangent<'py>(
    py: Python<'py>,
    degree: usize,
    knots: PyReadonlyArray1<'py, f64>,
    base_ctrl_qt: PyReadonlyArray2<'py, f64>,
    delta_ctrl: PyReadonlyArray2<'py, f64>,
    params: PyReadonlyArray1<'py, f64>,
    max_order: usize,
    bar_rot: Option<PyReadonlyArray3<'py, f64>>,
    bar_trans: Option<PyReadonlyArray2<'py, f64>>,
    bar_vel: Option<PyReadonlyArray2<'py, f64>>,
    bar_acc: Option<PyReadonlyArray2<'py, f64>>,
    bar_jerk: Option<PyReadonlyArray2<'py, f64>>,
) -> PyResult<VjpOut<'py>> {
    let knots_slice = as_c_slice_1d(&knots, "knots")?;
    let (n_ctrl, base_slice) = as_c_slice_2d(&base_ctrl_qt, 7, "base_ctrl_qt")?;
    let (n_delta, delta_slice) = as_c_slice_2d(&delta_ctrl, 6, "delta_ctrl")?;
    if n_ctrl != n_delta {
        return Err(domain_err(format!(
            "base_ctrl_qt and delta_ctrl must have matching lengths: {n_ctrl} vs {n_delta}"
        )));
    }
    let params_slice = as_c_slice_1d(&params, "params")?;
    let m = params_slice.len();

    let bar_rot_slice = match bar_rot.as_ref() {
        Some(arr) => {
            let (rows, s) = as_c_slice_3d(arr, 3, 3, "bar_rot")?;
            if rows != m {
                return Err(domain_err(format!(
                    "bar_rot length {rows} must match params length {m}"
                )));
            }
            Some(s)
        }
        None => None,
    };
    let bar_trans_slice = match bar_trans.as_ref() {
        Some(arr) => {
            let (rows, s) = as_c_slice_2d(arr, 3, "bar_trans")?;
            if rows != m {
                return Err(domain_err(format!(
                    "bar_trans length {rows} must match params length {m}"
                )));
            }
            Some(s)
        }
        None => None,
    };
    let bar_vel_slice = match bar_vel.as_ref() {
        Some(arr) => {
            let (rows, s) = as_c_slice_2d(arr, 6, "bar_vel")?;
            if rows != m {
                return Err(domain_err(format!(
                    "bar_vel length {rows} must match params length {m}"
                )));
            }
            Some(s)
        }
        None => None,
    };
    let bar_acc_slice = match bar_acc.as_ref() {
        Some(arr) => {
            let (rows, s) = as_c_slice_2d(arr, 6, "bar_acc")?;
            if rows != m {
                return Err(domain_err(format!(
                    "bar_acc length {rows} must match params length {m}"
                )));
            }
            Some(s)
        }
        None => None,
    };
    let bar_jerk_slice = match bar_jerk.as_ref() {
        Some(arr) => {
            let (rows, s) = as_c_slice_2d(arr, 6, "bar_jerk")?;
            if rows != m {
                return Err(domain_err(format!(
                    "bar_jerk length {rows} must match params length {m}"
                )));
            }
            Some(s)
        }
        None => None,
    };

    let (bar_delta_flat, bar_params) = py
        .detach(|| -> Result<(Vec<f64>, Vec<f64>), CoreLieError> {
            let poses = retract_se3_ctrl(base_slice, delta_slice)?;
            let spline = SE3Spline::new(degree, knots_slice.to_vec(), poses)?;
            let need_poses = bar_rot_slice.is_some() || bar_trans_slice.is_some();
            let mut eval_poses = if need_poses {
                let mut p = vec![SE3::identity(); m];
                spline.eval_batch_into(params_slice, &mut p)?;
                p
            } else {
                Vec::new()
            };

            let mut cotangents = Vec::with_capacity(m);
            for i in 0..m {
                let bar_rho = match bar_trans_slice {
                    Some(bt) => eval_poses[i].rotation().inverse().act(&[
                        bt[i * 3],
                        bt[i * 3 + 1],
                        bt[i * 3 + 2],
                    ]),
                    None => [0.0; 3],
                };
                let bar_theta = match bar_rot_slice {
                    Some(br) => {
                        let r = eval_poses[i].rotation().to_matrix();
                        rot_cotangent_to_body(&r, &br[i * 9..(i + 1) * 9])
                    }
                    None => [0.0; 3],
                };
                let pose_cot = [
                    bar_rho[0],
                    bar_rho[1],
                    bar_rho[2],
                    bar_theta[0],
                    bar_theta[1],
                    bar_theta[2],
                ];
                let vel_cot = match bar_vel_slice {
                    Some(bv) => [
                        bv[i * 6],
                        bv[i * 6 + 1],
                        bv[i * 6 + 2],
                        bv[i * 6 + 3],
                        bv[i * 6 + 4],
                        bv[i * 6 + 5],
                    ],
                    None => [0.0; 6],
                };
                let acc_cot = match bar_acc_slice {
                    Some(ba) => [
                        ba[i * 6],
                        ba[i * 6 + 1],
                        ba[i * 6 + 2],
                        ba[i * 6 + 3],
                        ba[i * 6 + 4],
                        ba[i * 6 + 5],
                    ],
                    None => [0.0; 6],
                };
                let jerk_cot = match bar_jerk_slice {
                    Some(bj) => [
                        bj[i * 6],
                        bj[i * 6 + 1],
                        bj[i * 6 + 2],
                        bj[i * 6 + 3],
                        bj[i * 6 + 4],
                        bj[i * 6 + 5],
                    ],
                    None => [0.0; 6],
                };
                cotangents.push(SE3JetCotangent {
                    pose: pose_cot,
                    vel: vel_cot,
                    acc: acc_cot,
                    jerk: jerk_cot,
                });
            }
            eval_poses.clear();

            let mut bar_eta_ctrl = vec![[0.0; 6]; n_ctrl];
            let mut bar_params = vec![0.0; m];
            spline.vjp_jets_batch_into(
                params_slice,
                max_order,
                &cotangents,
                &mut bar_eta_ctrl,
                &mut bar_params,
            )?;

            let mut bar_delta_flat = Vec::with_capacity(n_ctrl * 6);
            for (d_chunk, bar_eta) in delta_slice.chunks_exact(6).zip(bar_eta_ctrl.iter()) {
                let jr = SE3::right_jacobian(&[
                    d_chunk[0], d_chunk[1], d_chunk[2], d_chunk[3], d_chunk[4], d_chunk[5],
                ])?;
                let bar_delta = mat_transpose_mul_vec(&jr, bar_eta);
                bar_delta_flat.extend_from_slice(&bar_delta);
            }
            Ok((bar_delta_flat, bar_params))
        })
        .map_err(lie_err_to_py)?;

    Ok((
        vec_to_pyarray2(py, bar_delta_flat, n_ctrl, 6)?,
        vec_to_pyarray1(py, bar_params),
    ))
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (degree, knots, base_ctrl_q, delta_ctrl, params, max_order, d_delta_ctrl=None, d_params=None))]
fn jvp_so3_jets_from_tangent<'py>(
    py: Python<'py>,
    degree: usize,
    knots: PyReadonlyArray1<'py, f64>,
    base_ctrl_q: PyReadonlyArray2<'py, f64>,
    delta_ctrl: PyReadonlyArray2<'py, f64>,
    params: PyReadonlyArray1<'py, f64>,
    max_order: usize,
    d_delta_ctrl: Option<PyReadonlyArray2<'py, f64>>,
    d_params: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<SO3TangentJetsOut<'py>> {
    let knots_slice = as_c_slice_1d(&knots, "knots")?;
    let (n_ctrl, base_slice) = as_c_slice_2d(&base_ctrl_q, 4, "base_ctrl_q")?;
    let (n_delta, delta_slice) = as_c_slice_2d(&delta_ctrl, 3, "delta_ctrl")?;
    if n_ctrl != n_delta {
        return Err(domain_err(format!(
            "base_ctrl_q and delta_ctrl must have matching lengths: {n_ctrl} vs {n_delta}"
        )));
    }
    let params_slice = as_c_slice_1d(&params, "params")?;
    let m = params_slice.len();

    let d_delta_slice = match d_delta_ctrl.as_ref() {
        Some(arr) => {
            let (rows, s) = as_c_slice_2d(arr, 3, "d_delta_ctrl")?;
            if rows != n_ctrl {
                return Err(domain_err(format!(
                    "d_delta_ctrl length {rows} must match delta_ctrl length {n_ctrl}"
                )));
            }
            Some(s)
        }
        None => None,
    };
    let d_params_slice = match d_params.as_ref() {
        Some(arr) => {
            let s = as_c_slice_1d(arr, "d_params")?;
            if s.len() != m {
                return Err(domain_err(format!(
                    "d_params length {} must match params length {m}",
                    s.len()
                )));
            }
            Some(s)
        }
        None => None,
    };

    let out = py
        .detach(|| -> Result<SO3TangentBuffers, CoreLieError> {
            let poses = retract_so3_ctrl(base_slice, delta_slice)?;
            let spline = SO3Spline::new(degree, knots_slice.to_vec(), poses)?;
            let mut d_eta = vec![[0.0; 3]; n_ctrl];
            if let Some(dd_slice) = d_delta_slice {
                for (i, (d_chunk, dd_chunk)) in delta_slice
                    .chunks_exact(3)
                    .zip(dd_slice.chunks_exact(3))
                    .enumerate()
                {
                    let jr = SO3::right_jacobian(&[d_chunk[0], d_chunk[1], d_chunk[2]])?;
                    d_eta[i] = mat_mul_vec(&jr, &[dd_chunk[0], dd_chunk[1], dd_chunk[2]]);
                }
            }

            let mut ws = spline.diff_workspace()?;
            let mut rot = vec![0.0; m * 9];
            let mut vel = Vec::with_capacity(m * 3);
            let mut acc = Vec::with_capacity(m * 3);
            let mut jerk = Vec::with_capacity(m * 3);

            for (i, &u) in params_slice.iter().enumerate() {
                let d_u = d_params_slice.map_or(0.0, |s| s[i]);
                let (jet, tan) = spline.jvp_jet_with_workspace(
                    u,
                    max_order,
                    Side::Right,
                    &d_eta,
                    d_u,
                    &mut ws,
                )?;
                let r = jet.pose.to_matrix();
                rot_jvp_flat(&r, &tan.pose, &mut rot[i * 9..(i + 1) * 9]);
                vel.extend_from_slice(&tan.vel);
                acc.extend_from_slice(&tan.acc);
                jerk.extend_from_slice(&tan.jerk);
            }
            Ok(SO3TangentBuffers {
                rot,
                vel,
                acc,
                jerk,
            })
        })
        .map_err(lie_err_to_py)?;

    Ok((
        vec_to_pyarray3(py, out.rot, m, 3, 3)?,
        vec_to_pyarray2(py, out.vel, m, 3)?,
        vec_to_pyarray2(py, out.acc, m, 3)?,
        vec_to_pyarray2(py, out.jerk, m, 3)?,
    ))
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (degree, knots, base_ctrl_qt, delta_ctrl, params, max_order, d_delta_ctrl=None, d_params=None))]
fn jvp_se3_jets_from_tangent<'py>(
    py: Python<'py>,
    degree: usize,
    knots: PyReadonlyArray1<'py, f64>,
    base_ctrl_qt: PyReadonlyArray2<'py, f64>,
    delta_ctrl: PyReadonlyArray2<'py, f64>,
    params: PyReadonlyArray1<'py, f64>,
    max_order: usize,
    d_delta_ctrl: Option<PyReadonlyArray2<'py, f64>>,
    d_params: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<SE3TangentJetsOut<'py>> {
    let knots_slice = as_c_slice_1d(&knots, "knots")?;
    let (n_ctrl, base_slice) = as_c_slice_2d(&base_ctrl_qt, 7, "base_ctrl_qt")?;
    let (n_delta, delta_slice) = as_c_slice_2d(&delta_ctrl, 6, "delta_ctrl")?;
    if n_ctrl != n_delta {
        return Err(domain_err(format!(
            "base_ctrl_qt and delta_ctrl must have matching lengths: {n_ctrl} vs {n_delta}"
        )));
    }
    let params_slice = as_c_slice_1d(&params, "params")?;
    let m = params_slice.len();

    let d_delta_slice = match d_delta_ctrl.as_ref() {
        Some(arr) => {
            let (rows, s) = as_c_slice_2d(arr, 6, "d_delta_ctrl")?;
            if rows != n_ctrl {
                return Err(domain_err(format!(
                    "d_delta_ctrl length {rows} must match delta_ctrl length {n_ctrl}"
                )));
            }
            Some(s)
        }
        None => None,
    };
    let d_params_slice = match d_params.as_ref() {
        Some(arr) => {
            let s = as_c_slice_1d(arr, "d_params")?;
            if s.len() != m {
                return Err(domain_err(format!(
                    "d_params length {} must match params length {m}",
                    s.len()
                )));
            }
            Some(s)
        }
        None => None,
    };

    let out = py
        .detach(|| -> Result<SE3TangentBuffers, CoreLieError> {
            let poses = retract_se3_ctrl(base_slice, delta_slice)?;
            let spline = SE3Spline::new(degree, knots_slice.to_vec(), poses)?;
            let mut d_eta = vec![[0.0; 6]; n_ctrl];
            if let Some(dd_slice) = d_delta_slice {
                for (i, (d_chunk, dd_chunk)) in delta_slice
                    .chunks_exact(6)
                    .zip(dd_slice.chunks_exact(6))
                    .enumerate()
                {
                    let jr = SE3::right_jacobian(&[
                        d_chunk[0], d_chunk[1], d_chunk[2], d_chunk[3], d_chunk[4], d_chunk[5],
                    ])?;
                    d_eta[i] = mat_mul_vec(
                        &jr,
                        &[
                            dd_chunk[0],
                            dd_chunk[1],
                            dd_chunk[2],
                            dd_chunk[3],
                            dd_chunk[4],
                            dd_chunk[5],
                        ],
                    );
                }
            }

            let mut ws = spline.diff_workspace()?;
            let mut rot = vec![0.0; m * 9];
            let mut trans = Vec::with_capacity(m * 3);
            let mut vel = Vec::with_capacity(m * 6);
            let mut acc = Vec::with_capacity(m * 6);
            let mut jerk = Vec::with_capacity(m * 6);

            for (i, &u) in params_slice.iter().enumerate() {
                let d_u = d_params_slice.map_or(0.0, |s| s[i]);
                let (jet, tan) = spline.jvp_jet_with_workspace(
                    u,
                    max_order,
                    Side::Right,
                    &d_eta,
                    d_u,
                    &mut ws,
                )?;
                let r_pose = jet.pose.rotation();
                let r_mat = r_pose.to_matrix();
                let d_rho = [tan.pose[0], tan.pose[1], tan.pose[2]];
                let d_theta = [tan.pose[3], tan.pose[4], tan.pose[5]];
                rot_jvp_flat(&r_mat, &d_theta, &mut rot[i * 9..(i + 1) * 9]);
                trans.extend_from_slice(&r_pose.act(&d_rho));
                vel.extend_from_slice(&tan.vel);
                acc.extend_from_slice(&tan.acc);
                jerk.extend_from_slice(&tan.jerk);
            }
            Ok(SE3TangentBuffers {
                rot,
                trans,
                vel,
                acc,
                jerk,
            })
        })
        .map_err(lie_err_to_py)?;

    Ok((
        vec_to_pyarray3(py, out.rot, m, 3, 3)?,
        vec_to_pyarray2(py, out.trans, m, 3)?,
        vec_to_pyarray2(py, out.vel, m, 6)?,
        vec_to_pyarray2(py, out.acc, m, 6)?,
        vec_to_pyarray2(py, out.jerk, m, 6)?,
    ))
}

#[pyfunction]
fn so3_jet_jacobian_csr<'py>(
    py: Python<'py>,
    degree: usize,
    knots: PyReadonlyArray1<'py, f64>,
    ctrl_q: PyReadonlyArray2<'py, f64>,
    params: PyReadonlyArray1<'py, f64>,
    order: usize,
) -> PyResult<CsrOut<'py>> {
    let knots_slice = as_c_slice_1d(&knots, "knots")?;
    let (_n_ctrl, ctrl_slice) = as_c_slice_2d(&ctrl_q, 4, "ctrl_q")?;
    let params_slice = as_c_slice_1d(&params, "params")?;

    let csr = py
        .detach(|| -> Result<lieflow_core::CsrMatrix, CoreLieError> {
            let poses = parse_so3_slice(ctrl_slice)?;
            let spline = SO3Spline::new(degree, knots_slice.to_vec(), poses)?;
            spline.jet_jacobian_csr(params_slice, order)
        })
        .map_err(lie_err_to_py)?;

    let indices: Vec<i64> = csr.indices.into_iter().map(|v| v as i64).collect();
    let indptr: Vec<i64> = csr.indptr.into_iter().map(|v| v as i64).collect();
    Ok((
        vec_to_pyarray1(py, csr.data),
        vec_to_pyarray1(py, indices),
        vec_to_pyarray1(py, indptr),
        csr.nrows,
        csr.ncols,
    ))
}

#[pyfunction]
fn se3_jet_jacobian_csr<'py>(
    py: Python<'py>,
    degree: usize,
    knots: PyReadonlyArray1<'py, f64>,
    ctrl_qt: PyReadonlyArray2<'py, f64>,
    params: PyReadonlyArray1<'py, f64>,
    order: usize,
) -> PyResult<CsrOut<'py>> {
    let knots_slice = as_c_slice_1d(&knots, "knots")?;
    let (_n_ctrl, ctrl_slice) = as_c_slice_2d(&ctrl_qt, 7, "ctrl_qt")?;
    let params_slice = as_c_slice_1d(&params, "params")?;

    let csr = py
        .detach(|| -> Result<lieflow_core::CsrMatrix, CoreLieError> {
            let poses = parse_se3_slice(ctrl_slice)?;
            let spline = SE3Spline::new(degree, knots_slice.to_vec(), poses)?;
            spline.jet_jacobian_csr(params_slice, order)
        })
        .map_err(lie_err_to_py)?;

    let indices: Vec<i64> = csr.indices.into_iter().map(|v| v as i64).collect();
    let indptr: Vec<i64> = csr.indptr.into_iter().map(|v| v as i64).collect();
    Ok((
        vec_to_pyarray1(py, csr.data),
        vec_to_pyarray1(py, indices),
        vec_to_pyarray1(py, indptr),
        csr.nrows,
        csr.ncols,
    ))
}

#[pymodule]
fn _core(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    register_exceptions(py, m)?;
    m.add_function(wrap_pyfunction!(so3_exp, m)?)?;
    m.add_function(wrap_pyfunction!(so3_log, m)?)?;
    m.add_function(wrap_pyfunction!(so3_to_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(so3_rplus, m)?)?;
    m.add_function(wrap_pyfunction!(se3_exp, m)?)?;
    m.add_function(wrap_pyfunction!(se3_log, m)?)?;
    m.add_function(wrap_pyfunction!(se3_to_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(se3_rplus, m)?)?;
    m.add_function(wrap_pyfunction!(uniform_clamped_knots, m)?)?;
    m.add_function(wrap_pyfunction!(uniform_open_knots, m)?)?;
    m.add_function(wrap_pyfunction!(eval_so3_jets, m)?)?;
    m.add_function(wrap_pyfunction!(eval_se3_jets, m)?)?;
    m.add_function(wrap_pyfunction!(eval_so3_jets_from_tangent, m)?)?;
    m.add_function(wrap_pyfunction!(eval_se3_jets_from_tangent, m)?)?;
    m.add_function(wrap_pyfunction!(vjp_so3_jets_from_tangent, m)?)?;
    m.add_function(wrap_pyfunction!(vjp_se3_jets_from_tangent, m)?)?;
    m.add_function(wrap_pyfunction!(jvp_so3_jets_from_tangent, m)?)?;
    m.add_function(wrap_pyfunction!(jvp_se3_jets_from_tangent, m)?)?;
    m.add_function(wrap_pyfunction!(so3_jet_jacobian_csr, m)?)?;
    m.add_function(wrap_pyfunction!(se3_jet_jacobian_csr, m)?)?;
    Ok(())
}
