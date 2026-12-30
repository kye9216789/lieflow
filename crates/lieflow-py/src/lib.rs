#![forbid(unsafe_code)]

mod convert;
mod fit_py;

use convert::{
    all_finite, as_c_slice_1d, as_c_slice_2d, as_c_slice_3d, as_c_slice_dyn_last, checked_mul_len,
    domain_err, lie_err_to_py, mat_mul_vec, mat_transpose_mul_vec, parse_se3_slice,
    parse_so3_slice, register_exceptions, retract_se3_ctrl, retract_so3_ctrl,
    rot_cotangent_to_body, rot_jvp_flat, snapshot_slice, try_alloc_vec, try_with_capacity,
    vec_to_pyarray1, vec_to_pyarray2, vec_to_pyarray3, vec_to_pyarray_dyn, write_mat3_flat,
};
use lieflow_core::{
    BasisError as CoreBasisError, LieError as CoreLieError, SE3Jet, SE3JetCotangent, SE3Spline,
    SO3Jet, SO3JetCotangent, SO3Spline, Side, TwistFrame, SE3, SO3,
};
use numpy::{
    PyArray1, PyArray2, PyArray3, PyArrayDyn, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyReadonlyArrayDyn,
};
use pyo3::prelude::*;
use rtgeomdl_basis::knot::validate_knot_vector;

const MAX_KNOT_LEN: usize = 64_000_000;
const MAX_SPLINE_DERIV_ORDER: usize = 3;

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

fn validate_max_order(max_order: usize) -> Result<(), CoreLieError> {
    if max_order > MAX_SPLINE_DERIV_ORDER {
        return Err(CoreLieError::Basis(
            CoreBasisError::InvalidDerivativeOrder {
                order: max_order,
                min_order: 0,
                max_order: MAX_SPLINE_DERIV_ORDER,
            },
        ));
    }
    Ok(())
}

#[pyfunction]
fn so3_exp<'py>(
    py: Python<'py>,
    omega: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let (mut shape, slice) = as_c_slice_dyn_last(&omega, 3, "omega")?;
    let owned = snapshot_slice(slice).map_err(lie_err_to_py)?;
    let out = py
        .detach(move || -> Result<Vec<f64>, CoreLieError> {
            let cap = checked_mul_len(owned.len() / 3, 4)?;
            let mut buf = try_with_capacity(cap)?;
            for c in owned.chunks_exact(3) {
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
    let owned = snapshot_slice(slice).map_err(lie_err_to_py)?;
    let out = py
        .detach(move || -> Result<Vec<f64>, CoreLieError> {
            let cap = checked_mul_len(owned.len() / 4, 3)?;
            let mut buf = try_with_capacity(cap)?;
            for c in owned.chunks_exact(4) {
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
fn so3_from_matrix<'py>(
    py: Python<'py>,
    matrix: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let (mut shape, slice) = as_c_slice_dyn_last(&matrix, 3, "matrix")?;
    if shape.pop() != Some(3) {
        return Err(domain_err("expected trailing shape (3, 3)"));
    }
    let owned = snapshot_slice(slice).map_err(lie_err_to_py)?;
    let out = py
        .detach(move || -> Result<_, CoreLieError> {
            let mut q = try_with_capacity(owned.len() / 9 * 4)?;
            for m in owned.chunks_exact(9) {
                let r = std::array::from_fn(|i| std::array::from_fn(|j| m[3 * i + j]));
                q.extend_from_slice(&SO3::from_matrix(&r)?.quaternion());
            }
            Ok(q)
        })
        .map_err(lie_err_to_py)?;
    shape.push(4);
    vec_to_pyarray_dyn(py, out, &shape)
}

#[pyfunction]
fn so3_to_matrix<'py>(
    py: Python<'py>,
    q: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let (mut shape, slice) = as_c_slice_dyn_last(&q, 4, "q")?;
    let owned = snapshot_slice(slice).map_err(lie_err_to_py)?;
    let out = py
        .detach(move || -> Result<Vec<f64>, CoreLieError> {
            let count = owned.len() / 4;
            let len = checked_mul_len(count, 9)?;
            let mut buf = try_alloc_vec(len, 0.0)?;
            for (idx, c) in owned.chunks_exact(4).enumerate() {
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
    let q_owned = snapshot_slice(q_slice).map_err(lie_err_to_py)?;
    let d_owned = snapshot_slice(d_slice).map_err(lie_err_to_py)?;
    let out = py
        .detach(move || -> Result<Vec<f64>, CoreLieError> {
            let mut buf = try_with_capacity(q_owned.len())?;
            for (qc, dc) in q_owned.chunks_exact(4).zip(d_owned.chunks_exact(3)) {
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
    let owned = snapshot_slice(slice).map_err(lie_err_to_py)?;
    let out = py
        .detach(move || -> Result<Vec<f64>, CoreLieError> {
            let cap = checked_mul_len(owned.len() / 6, 7)?;
            let mut buf = try_with_capacity(cap)?;
            for c in owned.chunks_exact(6) {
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
    let owned = snapshot_slice(slice).map_err(lie_err_to_py)?;
    let out = py
        .detach(move || -> Result<Vec<f64>, CoreLieError> {
            let cap = checked_mul_len(owned.len() / 7, 6)?;
            let mut buf = try_with_capacity(cap)?;
            for c in owned.chunks_exact(7) {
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
    let owned = snapshot_slice(slice).map_err(lie_err_to_py)?;
    let out = py
        .detach(move || -> Result<Vec<f64>, CoreLieError> {
            let count = owned.len() / 7;
            let cap = checked_mul_len(count, 16)?;
            let mut buf = try_with_capacity(cap)?;
            for c in owned.chunks_exact(7) {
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
    let qt_owned = snapshot_slice(qt_slice).map_err(lie_err_to_py)?;
    let d_owned = snapshot_slice(d_slice).map_err(lie_err_to_py)?;
    let out = py
        .detach(move || -> Result<Vec<f64>, CoreLieError> {
            let mut buf = try_with_capacity(qt_owned.len())?;
            for (qc, dc) in qt_owned.chunks_exact(7).zip(d_owned.chunks_exact(6)) {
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
#[pyo3(signature=(degree,num_ctrl,t0=0.0,t1=1.0))]
fn uniform_clamped_knots<'py>(
    py: Python<'py>,
    degree: usize,
    num_ctrl: usize,
    t0: f64,
    t1: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let knots = lieflow_core::uniform_clamped_knots_range(degree, num_ctrl, t0, t1)
        .map_err(lie_err_to_py)?;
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
        .ok_or_else(|| {
            lie_err_to_py(CoreLieError::Basis(CoreBasisError::InvalidRange {
                reason: "knot vector length overflows usize",
            }))
        })?;
    if knot_len > MAX_KNOT_LEN {
        return Err(lie_err_to_py(CoreLieError::Basis(
            CoreBasisError::InvalidRange {
                reason: "knot vector size exceeds available memory",
            },
        )));
    }
    let mut knots = try_with_capacity(knot_len).map_err(lie_err_to_py)?;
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
    validate_knot_vector(&knots, degree, num_ctrl, false, true)
        .map_err(|_| lie_err_to_py(CoreLieError::InvalidKnotVector))?;
    Ok(vec_to_pyarray1(py, knots))
}

fn parse_frame(frame: &str) -> PyResult<TwistFrame> {
    match frame {
        "body" => Ok(TwistFrame::Body),
        "spatial" => Ok(TwistFrame::Spatial),
        "world" => Ok(TwistFrame::World),
        _ => Err(domain_err("frame must be body, spatial or world")),
    }
}

#[pyfunction]
#[pyo3(signature=(degree,knots,ctrl_q,params,max_order,*,frame="body"))]
fn eval_so3_jets<'py>(
    py: Python<'py>,
    degree: usize,
    knots: PyReadonlyArray1<'py, f64>,
    ctrl_q: PyReadonlyArray2<'py, f64>,
    params: PyReadonlyArray1<'py, f64>,
    max_order: usize,
    frame: &str,
) -> PyResult<SO3JetsOut<'py>> {
    let frame = parse_frame(frame)?;
    let knots_owned = snapshot_slice(as_c_slice_1d(&knots, "knots")?).map_err(lie_err_to_py)?;
    let (_n_ctrl, ctrl_slice) = as_c_slice_2d(&ctrl_q, 4, "ctrl_q")?;
    let ctrl_owned = snapshot_slice(ctrl_slice).map_err(lie_err_to_py)?;
    let params_owned = snapshot_slice(as_c_slice_1d(&params, "params")?).map_err(lie_err_to_py)?;
    let m = params_owned.len();

    let out = py
        .detach(move || -> Result<SO3JetsBuffers, CoreLieError> {
            let poses = parse_so3_slice(&ctrl_owned)?;
            let spline = SO3Spline::new(degree, knots_owned, poses)?;
            let mut jets = try_alloc_vec(
                m,
                SO3Jet {
                    pose: SO3::identity(),
                    vel: [0.0; 3],
                    acc: [0.0; 3],
                    jerk: [0.0; 3],
                },
            )?;
            spline.eval_jets_batch_into(&params_owned, max_order, &mut jets)?;
            let mut q = try_with_capacity(checked_mul_len(m, 4)?)?;
            let mut rot = try_alloc_vec(checked_mul_len(m, 9)?, 0.0)?;
            let mut vel = try_with_capacity(checked_mul_len(m, 3)?)?;
            let mut acc = try_with_capacity(checked_mul_len(m, 3)?)?;
            let mut jerk = try_with_capacity(checked_mul_len(m, 3)?)?;
            for (i, jet) in jets.iter().enumerate() {
                let jet = jet.in_frame(frame, max_order)?;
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

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature=(degree,knots,ctrl_qt,params,max_order,*,split=false,frame="body"))]
fn eval_se3_jets<'py>(
    py: Python<'py>,
    degree: usize,
    knots: PyReadonlyArray1<'py, f64>,
    ctrl_qt: PyReadonlyArray2<'py, f64>,
    params: PyReadonlyArray1<'py, f64>,
    max_order: usize,
    split: bool,
    frame: &str,
) -> PyResult<SE3JetsOut<'py>> {
    let frame = parse_frame(frame)?;
    let knots_owned = snapshot_slice(as_c_slice_1d(&knots, "knots")?).map_err(lie_err_to_py)?;
    let (_n_ctrl, ctrl_slice) = as_c_slice_2d(&ctrl_qt, 7, "ctrl_qt")?;
    let ctrl_owned = snapshot_slice(ctrl_slice).map_err(lie_err_to_py)?;
    let params_owned = snapshot_slice(as_c_slice_1d(&params, "params")?).map_err(lie_err_to_py)?;
    let m = params_owned.len();

    let out = py
        .detach(move || -> Result<SE3JetsBuffers, CoreLieError> {
            let poses = parse_se3_slice(&ctrl_owned)?;

            let mut jets = try_alloc_vec(
                m,
                SE3Jet {
                    pose: SE3::identity(),
                    vel: [0.0; 6],
                    acc: [0.0; 6],
                    jerk: [0.0; 6],
                },
            )?;
            if split {
                let spline = lieflow_core::SplitSE3Spline::new(degree, knots_owned, poses)?;
                validate_max_order(max_order)?;
                let mut ws = spline.workspace()?;
                for (&u, jet) in params_owned.iter().zip(&mut jets) {
                    *jet = spline.eval_jet_with_workspace_in_frame(
                        u,
                        max_order,
                        Side::Right,
                        frame,
                        &mut ws,
                    )?;
                }
            } else {
                SE3Spline::new(degree, knots_owned, poses)?.eval_jets_batch_into(
                    &params_owned,
                    max_order,
                    &mut jets,
                )?;
            }
            let mut qt = try_with_capacity(checked_mul_len(m, 7)?)?;
            let mut rot = try_alloc_vec(checked_mul_len(m, 9)?, 0.0)?;
            let mut trans = try_with_capacity(checked_mul_len(m, 3)?)?;
            let mut vel = try_with_capacity(checked_mul_len(m, 6)?)?;
            let mut acc = try_with_capacity(checked_mul_len(m, 6)?)?;
            let mut jerk = try_with_capacity(checked_mul_len(m, 6)?)?;
            for (i, jet) in jets.iter().enumerate() {
                let jet = if split {
                    *jet
                } else {
                    jet.in_frame(frame, max_order)?
                };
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

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature=(degree,knots,base_ctrl_q,delta_ctrl,params,max_order,*,left=false))]
fn eval_so3_jets_from_tangent<'py>(
    py: Python<'py>,
    degree: usize,
    knots: PyReadonlyArray1<'py, f64>,
    base_ctrl_q: PyReadonlyArray2<'py, f64>,
    delta_ctrl: PyReadonlyArray2<'py, f64>,
    params: PyReadonlyArray1<'py, f64>,
    max_order: usize,
    left: bool,
) -> PyResult<SO3TangentJetsOut<'py>> {
    let knots_owned = snapshot_slice(as_c_slice_1d(&knots, "knots")?).map_err(lie_err_to_py)?;
    let (n_base, base_slice) = as_c_slice_2d(&base_ctrl_q, 4, "base_ctrl_q")?;
    let (n_delta, delta_slice) = as_c_slice_2d(&delta_ctrl, 3, "delta_ctrl")?;
    if n_base != n_delta {
        return Err(domain_err(format!(
            "base_ctrl_q and delta_ctrl must have matching lengths: {n_base} vs {n_delta}"
        )));
    }
    let base_owned = snapshot_slice(base_slice).map_err(lie_err_to_py)?;
    let delta_owned = snapshot_slice(delta_slice).map_err(lie_err_to_py)?;
    let params_owned = snapshot_slice(as_c_slice_1d(&params, "params")?).map_err(lie_err_to_py)?;
    let m = params_owned.len();

    let out = py
        .detach(move || -> Result<SO3TangentBuffers, CoreLieError> {
            let poses = retract_so3_ctrl(&base_owned, &delta_owned)?;
            let spline = SO3Spline::new(degree, knots_owned, poses)?;
            let mut jets = try_alloc_vec(
                m,
                SO3Jet {
                    pose: SO3::identity(),
                    vel: [0.0; 3],
                    acc: [0.0; 3],
                    jerk: [0.0; 3],
                },
            )?;
            if left {
                let mut ws = spline.workspace()?;
                for (x, &u) in jets.iter_mut().zip(&params_owned) {
                    *x = spline.eval_jet_with_workspace(u, max_order, Side::Left, &mut ws)?;
                }
            } else {
                spline.eval_jets_batch_into(&params_owned, max_order, &mut jets)?;
            }
            let mut rot = try_alloc_vec(checked_mul_len(m, 9)?, 0.0)?;
            let mut vel = try_with_capacity(checked_mul_len(m, 3)?)?;
            let mut acc = try_with_capacity(checked_mul_len(m, 3)?)?;
            let mut jerk = try_with_capacity(checked_mul_len(m, 3)?)?;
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

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature=(degree,knots,base_ctrl_qt,delta_ctrl,params,max_order,*,left=false))]
fn eval_se3_jets_from_tangent<'py>(
    py: Python<'py>,
    degree: usize,
    knots: PyReadonlyArray1<'py, f64>,
    base_ctrl_qt: PyReadonlyArray2<'py, f64>,
    delta_ctrl: PyReadonlyArray2<'py, f64>,
    params: PyReadonlyArray1<'py, f64>,
    max_order: usize,
    left: bool,
) -> PyResult<SE3TangentJetsOut<'py>> {
    let knots_owned = snapshot_slice(as_c_slice_1d(&knots, "knots")?).map_err(lie_err_to_py)?;
    let (n_base, base_slice) = as_c_slice_2d(&base_ctrl_qt, 7, "base_ctrl_qt")?;
    let (n_delta, delta_slice) = as_c_slice_2d(&delta_ctrl, 6, "delta_ctrl")?;
    if n_base != n_delta {
        return Err(domain_err(format!(
            "base_ctrl_qt and delta_ctrl must have matching lengths: {n_base} vs {n_delta}"
        )));
    }
    let base_owned = snapshot_slice(base_slice).map_err(lie_err_to_py)?;
    let delta_owned = snapshot_slice(delta_slice).map_err(lie_err_to_py)?;
    let params_owned = snapshot_slice(as_c_slice_1d(&params, "params")?).map_err(lie_err_to_py)?;
    let m = params_owned.len();

    let out = py
        .detach(move || -> Result<SE3TangentBuffers, CoreLieError> {
            let poses = retract_se3_ctrl(&base_owned, &delta_owned)?;
            let spline = SE3Spline::new(degree, knots_owned, poses)?;
            let mut jets = try_alloc_vec(
                m,
                SE3Jet {
                    pose: SE3::identity(),
                    vel: [0.0; 6],
                    acc: [0.0; 6],
                    jerk: [0.0; 6],
                },
            )?;
            if left {
                let mut ws = spline.workspace()?;
                for (x, &u) in jets.iter_mut().zip(&params_owned) {
                    *x = spline.eval_jet_with_workspace(u, max_order, Side::Left, &mut ws)?;
                }
            } else {
                spline.eval_jets_batch_into(&params_owned, max_order, &mut jets)?;
            }
            let mut rot = try_alloc_vec(checked_mul_len(m, 9)?, 0.0)?;
            let mut trans = try_with_capacity(checked_mul_len(m, 3)?)?;
            let mut vel = try_with_capacity(checked_mul_len(m, 6)?)?;
            let mut acc = try_with_capacity(checked_mul_len(m, 6)?)?;
            let mut jerk = try_with_capacity(checked_mul_len(m, 6)?)?;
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
#[pyo3(signature=(degree,knots,base_ctrl_q,delta_ctrl,params,max_order, bar_rot=None, bar_vel=None, bar_acc=None, bar_jerk=None,*,left=false))]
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
    left: bool,
) -> PyResult<VjpOut<'py>> {
    let knots_owned = snapshot_slice(as_c_slice_1d(&knots, "knots")?).map_err(lie_err_to_py)?;
    let (n_ctrl, base_slice) = as_c_slice_2d(&base_ctrl_q, 4, "base_ctrl_q")?;
    let (n_delta, delta_slice) = as_c_slice_2d(&delta_ctrl, 3, "delta_ctrl")?;
    if n_ctrl != n_delta {
        return Err(domain_err(format!(
            "base_ctrl_q and delta_ctrl must have matching lengths: {n_ctrl} vs {n_delta}"
        )));
    }
    let base_owned = snapshot_slice(base_slice).map_err(lie_err_to_py)?;
    let delta_owned = snapshot_slice(delta_slice).map_err(lie_err_to_py)?;
    let params_owned = snapshot_slice(as_c_slice_1d(&params, "params")?).map_err(lie_err_to_py)?;
    let m = params_owned.len();

    let bar_rot_owned = match bar_rot.as_ref() {
        Some(arr) => {
            let (rows, s) = as_c_slice_3d(arr, 3, 3, "bar_rot")?;
            if rows != m {
                return Err(domain_err(format!(
                    "bar_rot length {rows} must match params length {m}"
                )));
            }
            Some(snapshot_slice(s).map_err(lie_err_to_py)?)
        }
        None => None,
    };
    let bar_vel_owned = match bar_vel.as_ref() {
        Some(arr) => {
            let (rows, s) = as_c_slice_2d(arr, 3, "bar_vel")?;
            if rows != m {
                return Err(domain_err(format!(
                    "bar_vel length {rows} must match params length {m}"
                )));
            }
            Some(snapshot_slice(s).map_err(lie_err_to_py)?)
        }
        None => None,
    };
    let bar_acc_owned = match bar_acc.as_ref() {
        Some(arr) => {
            let (rows, s) = as_c_slice_2d(arr, 3, "bar_acc")?;
            if rows != m {
                return Err(domain_err(format!(
                    "bar_acc length {rows} must match params length {m}"
                )));
            }
            Some(snapshot_slice(s).map_err(lie_err_to_py)?)
        }
        None => None,
    };
    let bar_jerk_owned = match bar_jerk.as_ref() {
        Some(arr) => {
            let (rows, s) = as_c_slice_2d(arr, 3, "bar_jerk")?;
            if rows != m {
                return Err(domain_err(format!(
                    "bar_jerk length {rows} must match params length {m}"
                )));
            }
            Some(snapshot_slice(s).map_err(lie_err_to_py)?)
        }
        None => None,
    };

    let (bar_delta_flat, bar_params) = py
        .detach(move || -> Result<(Vec<f64>, Vec<f64>), CoreLieError> {
            validate_max_order(max_order)?;
            if bar_rot_owned.as_deref().is_some_and(|s| !all_finite(s))
                || bar_vel_owned.as_deref().is_some_and(|s| !all_finite(s))
                || bar_acc_owned.as_deref().is_some_and(|s| !all_finite(s))
                || bar_jerk_owned.as_deref().is_some_and(|s| !all_finite(s))
            {
                return Err(CoreLieError::NonFiniteInput);
            }
            let poses = retract_so3_ctrl(&base_owned, &delta_owned)?;
            let spline = SO3Spline::new(degree, knots_owned, poses)?;
            let mut eval_poses = if bar_rot_owned.is_some() {
                let mut p = try_alloc_vec(m, SO3::identity())?;
                if left {
                    let mut ws = spline.workspace()?;
                    for (x, &u) in p.iter_mut().zip(&params_owned) {
                        *x = spline
                            .eval_jet_with_workspace(u, 0, Side::Left, &mut ws)?
                            .pose;
                    }
                } else {
                    spline.eval_batch_into(&params_owned, &mut p)?;
                }
                p
            } else {
                Vec::new()
            };

            let mut cotangents = try_with_capacity(m)?;
            for i in 0..m {
                let pose_cot = match bar_rot_owned.as_deref() {
                    Some(br) => {
                        let r = eval_poses[i].to_matrix();
                        let c = rot_cotangent_to_body(&r, &br[i * 9..(i + 1) * 9]);
                        if !all_finite(&c) {
                            return Err(CoreLieError::NumericalOverflow);
                        }
                        c
                    }
                    None => [0.0; 3],
                };
                let vel_cot = match bar_vel_owned.as_deref() {
                    Some(bv) => [bv[i * 3], bv[i * 3 + 1], bv[i * 3 + 2]],
                    None => [0.0; 3],
                };
                let acc_cot = match bar_acc_owned.as_deref() {
                    Some(ba) => [ba[i * 3], ba[i * 3 + 1], ba[i * 3 + 2]],
                    None => [0.0; 3],
                };
                let jerk_cot = match bar_jerk_owned.as_deref() {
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

            let mut bar_eta_ctrl = try_alloc_vec(n_ctrl, [0.0; 3])?;
            let mut bar_params = try_alloc_vec(m, 0.0)?;
            if left {
                let mut ws = spline.diff_workspace()?;
                let mut active = try_alloc_vec(degree + 1, [0.; 3])?;
                for (i, &u) in params_owned.iter().enumerate() {
                    let (_, first, g) = spline.vjp_jet_active_with_workspace_into(
                        u,
                        max_order,
                        Side::Left,
                        &cotangents[i],
                        &mut active,
                        &mut ws,
                    )?;
                    bar_params[i] = g;
                    for (dst, x) in bar_eta_ctrl[first..].iter_mut().zip(&active) {
                        for j in 0..3 {
                            dst[j] += x[j];
                        }
                    }
                }
            } else {
                spline.vjp_jets_batch_into(
                    &params_owned,
                    max_order,
                    &cotangents,
                    &mut bar_eta_ctrl,
                    &mut bar_params,
                )?;
            }

            let mut bar_delta_flat = try_with_capacity(checked_mul_len(n_ctrl, 3)?)?;
            for (d_chunk, bar_eta) in delta_owned.chunks_exact(3).zip(bar_eta_ctrl.iter()) {
                let jr = SO3::right_jacobian(&[d_chunk[0], d_chunk[1], d_chunk[2]])?;
                let bar_delta = mat_transpose_mul_vec(&jr, bar_eta);
                if !all_finite(&bar_delta) {
                    return Err(CoreLieError::NumericalOverflow);
                }
                bar_delta_flat.extend_from_slice(&bar_delta);
            }
            if !all_finite(&bar_params) {
                return Err(CoreLieError::NumericalOverflow);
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
#[pyo3(signature = (degree, knots, base_ctrl_qt, delta_ctrl, params, max_order, bar_rot=None, bar_trans=None, bar_vel=None, bar_acc=None, bar_jerk=None, *, left=false))]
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
    left: bool,
) -> PyResult<VjpOut<'py>> {
    let knots_owned = snapshot_slice(as_c_slice_1d(&knots, "knots")?).map_err(lie_err_to_py)?;
    let (n_ctrl, base_slice) = as_c_slice_2d(&base_ctrl_qt, 7, "base_ctrl_qt")?;
    let (n_delta, delta_slice) = as_c_slice_2d(&delta_ctrl, 6, "delta_ctrl")?;
    if n_ctrl != n_delta {
        return Err(domain_err(format!(
            "base_ctrl_qt and delta_ctrl must have matching lengths: {n_ctrl} vs {n_delta}"
        )));
    }
    let base_owned = snapshot_slice(base_slice).map_err(lie_err_to_py)?;
    let delta_owned = snapshot_slice(delta_slice).map_err(lie_err_to_py)?;
    let params_owned = snapshot_slice(as_c_slice_1d(&params, "params")?).map_err(lie_err_to_py)?;
    let m = params_owned.len();

    let bar_rot_owned = match bar_rot.as_ref() {
        Some(arr) => {
            let (rows, s) = as_c_slice_3d(arr, 3, 3, "bar_rot")?;
            if rows != m {
                return Err(domain_err(format!(
                    "bar_rot length {rows} must match params length {m}"
                )));
            }
            Some(snapshot_slice(s).map_err(lie_err_to_py)?)
        }
        None => None,
    };
    let bar_trans_owned = match bar_trans.as_ref() {
        Some(arr) => {
            let (rows, s) = as_c_slice_2d(arr, 3, "bar_trans")?;
            if rows != m {
                return Err(domain_err(format!(
                    "bar_trans length {rows} must match params length {m}"
                )));
            }
            Some(snapshot_slice(s).map_err(lie_err_to_py)?)
        }
        None => None,
    };
    let bar_vel_owned = match bar_vel.as_ref() {
        Some(arr) => {
            let (rows, s) = as_c_slice_2d(arr, 6, "bar_vel")?;
            if rows != m {
                return Err(domain_err(format!(
                    "bar_vel length {rows} must match params length {m}"
                )));
            }
            Some(snapshot_slice(s).map_err(lie_err_to_py)?)
        }
        None => None,
    };
    let bar_acc_owned = match bar_acc.as_ref() {
        Some(arr) => {
            let (rows, s) = as_c_slice_2d(arr, 6, "bar_acc")?;
            if rows != m {
                return Err(domain_err(format!(
                    "bar_acc length {rows} must match params length {m}"
                )));
            }
            Some(snapshot_slice(s).map_err(lie_err_to_py)?)
        }
        None => None,
    };
    let bar_jerk_owned = match bar_jerk.as_ref() {
        Some(arr) => {
            let (rows, s) = as_c_slice_2d(arr, 6, "bar_jerk")?;
            if rows != m {
                return Err(domain_err(format!(
                    "bar_jerk length {rows} must match params length {m}"
                )));
            }
            Some(snapshot_slice(s).map_err(lie_err_to_py)?)
        }
        None => None,
    };

    let (bar_delta_flat, bar_params) = py
        .detach(move || -> Result<(Vec<f64>, Vec<f64>), CoreLieError> {
            validate_max_order(max_order)?;
            if bar_rot_owned.as_deref().is_some_and(|s| !all_finite(s))
                || bar_trans_owned.as_deref().is_some_and(|s| !all_finite(s))
                || bar_vel_owned.as_deref().is_some_and(|s| !all_finite(s))
                || bar_acc_owned.as_deref().is_some_and(|s| !all_finite(s))
                || bar_jerk_owned.as_deref().is_some_and(|s| !all_finite(s))
            {
                return Err(CoreLieError::NonFiniteInput);
            }
            let poses = retract_se3_ctrl(&base_owned, &delta_owned)?;
            let spline = SE3Spline::new(degree, knots_owned, poses)?;
            let need_poses = bar_rot_owned.is_some() || bar_trans_owned.is_some();
            let mut eval_poses = if need_poses {
                let mut p = try_alloc_vec(m, SE3::identity())?;
                if left {
                    let mut ws = spline.workspace()?;
                    for (x, &u) in p.iter_mut().zip(&params_owned) {
                        *x = spline
                            .eval_jet_with_workspace(u, 0, Side::Left, &mut ws)?
                            .pose;
                    }
                } else {
                    spline.eval_batch_into(&params_owned, &mut p)?;
                }
                p
            } else {
                Vec::new()
            };

            let mut cotangents = try_with_capacity(m)?;
            for i in 0..m {
                let bar_rho = match bar_trans_owned.as_deref() {
                    Some(bt) => eval_poses[i].rotation().inverse().act(&[
                        bt[i * 3],
                        bt[i * 3 + 1],
                        bt[i * 3 + 2],
                    ]),
                    None => [0.0; 3],
                };
                let bar_theta = match bar_rot_owned.as_deref() {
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
                if !all_finite(&pose_cot) {
                    return Err(CoreLieError::NumericalOverflow);
                }
                let vel_cot = match bar_vel_owned.as_deref() {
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
                let acc_cot = match bar_acc_owned.as_deref() {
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
                let jerk_cot = match bar_jerk_owned.as_deref() {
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

            let mut bar_eta_ctrl = try_alloc_vec(n_ctrl, [0.0; 6])?;
            let mut bar_params = try_alloc_vec(m, 0.0)?;
            if left {
                let mut ws = spline.diff_workspace()?;
                let mut active = try_alloc_vec(degree + 1, [0.; 6])?;
                for (i, &u) in params_owned.iter().enumerate() {
                    let (_, first, g) = spline.vjp_jet_active_with_workspace_into(
                        u,
                        max_order,
                        Side::Left,
                        &cotangents[i],
                        &mut active,
                        &mut ws,
                    )?;
                    bar_params[i] = g;
                    for (dst, x) in bar_eta_ctrl[first..].iter_mut().zip(&active) {
                        for j in 0..6 {
                            dst[j] += x[j];
                        }
                    }
                }
            } else {
                spline.vjp_jets_batch_into(
                    &params_owned,
                    max_order,
                    &cotangents,
                    &mut bar_eta_ctrl,
                    &mut bar_params,
                )?;
            }
            let mut bar_delta_flat = try_with_capacity(checked_mul_len(n_ctrl, 6)?)?;
            for (d_chunk, bar_eta) in delta_owned.chunks_exact(6).zip(bar_eta_ctrl.iter()) {
                let jr = SE3::right_jacobian(&[
                    d_chunk[0], d_chunk[1], d_chunk[2], d_chunk[3], d_chunk[4], d_chunk[5],
                ])?;
                let bar_delta = mat_transpose_mul_vec(&jr, bar_eta);
                if !all_finite(&bar_delta) {
                    return Err(CoreLieError::NumericalOverflow);
                }
                bar_delta_flat.extend_from_slice(&bar_delta);
            }
            if !all_finite(&bar_params) {
                return Err(CoreLieError::NumericalOverflow);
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
#[pyo3(signature=(degree,knots,base_ctrl_q,delta_ctrl,params,max_order, d_delta_ctrl=None, d_params=None,*,left=false))]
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
    left: bool,
) -> PyResult<SO3TangentJetsOut<'py>> {
    let knots_owned = snapshot_slice(as_c_slice_1d(&knots, "knots")?).map_err(lie_err_to_py)?;
    let (n_ctrl, base_slice) = as_c_slice_2d(&base_ctrl_q, 4, "base_ctrl_q")?;
    let (n_delta, delta_slice) = as_c_slice_2d(&delta_ctrl, 3, "delta_ctrl")?;
    if n_ctrl != n_delta {
        return Err(domain_err(format!(
            "base_ctrl_q and delta_ctrl must have matching lengths: {n_ctrl} vs {n_delta}"
        )));
    }
    let base_owned = snapshot_slice(base_slice).map_err(lie_err_to_py)?;
    let delta_owned = snapshot_slice(delta_slice).map_err(lie_err_to_py)?;
    let params_owned = snapshot_slice(as_c_slice_1d(&params, "params")?).map_err(lie_err_to_py)?;
    let m = params_owned.len();

    let d_delta_owned = match d_delta_ctrl.as_ref() {
        Some(arr) => {
            let (rows, s) = as_c_slice_2d(arr, 3, "d_delta_ctrl")?;
            if rows != n_ctrl {
                return Err(domain_err(format!(
                    "d_delta_ctrl length {rows} must match delta_ctrl length {n_ctrl}"
                )));
            }
            Some(snapshot_slice(s).map_err(lie_err_to_py)?)
        }
        None => None,
    };
    let d_params_owned = match d_params.as_ref() {
        Some(arr) => {
            let s = as_c_slice_1d(arr, "d_params")?;
            if s.len() != m {
                return Err(domain_err(format!(
                    "d_params length {} must match params length {m}",
                    s.len()
                )));
            }
            Some(snapshot_slice(s).map_err(lie_err_to_py)?)
        }
        None => None,
    };

    let out = py
        .detach(move || -> Result<SO3TangentBuffers, CoreLieError> {
            validate_max_order(max_order)?;
            if d_delta_owned.as_deref().is_some_and(|s| !all_finite(s))
                || d_params_owned.as_deref().is_some_and(|s| !all_finite(s))
            {
                return Err(CoreLieError::NonFiniteInput);
            }
            let poses = retract_so3_ctrl(&base_owned, &delta_owned)?;
            let spline = SO3Spline::new(degree, knots_owned, poses)?;
            let mut d_eta = try_alloc_vec(n_ctrl, [0.0; 3])?;
            if let Some(dd_slice) = d_delta_owned.as_deref() {
                for (i, (d_chunk, dd_chunk)) in delta_owned
                    .chunks_exact(3)
                    .zip(dd_slice.chunks_exact(3))
                    .enumerate()
                {
                    let jr = SO3::right_jacobian(&[d_chunk[0], d_chunk[1], d_chunk[2]])?;
                    d_eta[i] = mat_mul_vec(&jr, &[dd_chunk[0], dd_chunk[1], dd_chunk[2]]);
                    if !all_finite(&d_eta[i]) {
                        return Err(CoreLieError::NumericalOverflow);
                    }
                }
            }

            let mut ws = spline.diff_workspace()?;
            let mut rot = try_alloc_vec(checked_mul_len(m, 9)?, 0.0)?;
            let mut vel = try_with_capacity(checked_mul_len(m, 3)?)?;
            let mut acc = try_with_capacity(checked_mul_len(m, 3)?)?;
            let mut jerk = try_with_capacity(checked_mul_len(m, 3)?)?;

            for (i, &u) in params_owned.iter().enumerate() {
                let d_u = d_params_owned.as_deref().map_or(0.0, |s| s[i]);
                let (jet, tan) = spline.jvp_jet_with_workspace(
                    u,
                    max_order,
                    if left { Side::Left } else { Side::Right },
                    &d_eta,
                    d_u,
                    &mut ws,
                )?;
                let r = jet.pose.to_matrix();
                let rot_slot = &mut rot[i * 9..(i + 1) * 9];
                rot_jvp_flat(&r, &tan.pose, rot_slot);
                if !all_finite(rot_slot) {
                    return Err(CoreLieError::NumericalOverflow);
                }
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
#[pyo3(signature = (degree, knots, base_ctrl_qt, delta_ctrl, params, max_order, d_delta_ctrl=None, d_params=None, *, left=false))]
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
    left: bool,
) -> PyResult<SE3TangentJetsOut<'py>> {
    let knots_owned = snapshot_slice(as_c_slice_1d(&knots, "knots")?).map_err(lie_err_to_py)?;
    let (n_ctrl, base_slice) = as_c_slice_2d(&base_ctrl_qt, 7, "base_ctrl_qt")?;
    let (n_delta, delta_slice) = as_c_slice_2d(&delta_ctrl, 6, "delta_ctrl")?;
    if n_ctrl != n_delta {
        return Err(domain_err(format!(
            "base_ctrl_qt and delta_ctrl must have matching lengths: {n_ctrl} vs {n_delta}"
        )));
    }
    let base_owned = snapshot_slice(base_slice).map_err(lie_err_to_py)?;
    let delta_owned = snapshot_slice(delta_slice).map_err(lie_err_to_py)?;
    let params_owned = snapshot_slice(as_c_slice_1d(&params, "params")?).map_err(lie_err_to_py)?;
    let m = params_owned.len();

    let d_delta_owned = match d_delta_ctrl.as_ref() {
        Some(arr) => {
            let (rows, s) = as_c_slice_2d(arr, 6, "d_delta_ctrl")?;
            if rows != n_ctrl {
                return Err(domain_err(format!(
                    "d_delta_ctrl length {rows} must match delta_ctrl length {n_ctrl}"
                )));
            }
            Some(snapshot_slice(s).map_err(lie_err_to_py)?)
        }
        None => None,
    };
    let d_params_owned = match d_params.as_ref() {
        Some(arr) => {
            let s = as_c_slice_1d(arr, "d_params")?;
            if s.len() != m {
                return Err(domain_err(format!(
                    "d_params length {} must match params length {m}",
                    s.len()
                )));
            }
            Some(snapshot_slice(s).map_err(lie_err_to_py)?)
        }
        None => None,
    };

    let out = py
        .detach(move || -> Result<SE3TangentBuffers, CoreLieError> {
            validate_max_order(max_order)?;
            if d_delta_owned.as_deref().is_some_and(|s| !all_finite(s))
                || d_params_owned.as_deref().is_some_and(|s| !all_finite(s))
            {
                return Err(CoreLieError::NonFiniteInput);
            }
            let poses = retract_se3_ctrl(&base_owned, &delta_owned)?;
            let spline = SE3Spline::new(degree, knots_owned, poses)?;
            let mut d_eta = try_alloc_vec(n_ctrl, [0.0; 6])?;
            if let Some(dd_slice) = d_delta_owned.as_deref() {
                for (i, (d_chunk, dd_chunk)) in delta_owned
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
                    if !all_finite(&d_eta[i]) {
                        return Err(CoreLieError::NumericalOverflow);
                    }
                }
            }

            let mut ws = spline.diff_workspace()?;
            let mut rot = try_alloc_vec(checked_mul_len(m, 9)?, 0.0)?;
            let mut trans = try_with_capacity(checked_mul_len(m, 3)?)?;
            let mut vel = try_with_capacity(checked_mul_len(m, 6)?)?;
            let mut acc = try_with_capacity(checked_mul_len(m, 6)?)?;
            let mut jerk = try_with_capacity(checked_mul_len(m, 6)?)?;

            for (i, &u) in params_owned.iter().enumerate() {
                let d_u = d_params_owned.as_deref().map_or(0.0, |s| s[i]);
                let (jet, tan) = spline.jvp_jet_with_workspace(
                    u,
                    max_order,
                    if left { Side::Left } else { Side::Right },
                    &d_eta,
                    d_u,
                    &mut ws,
                )?;
                let r_pose = jet.pose.rotation();
                let r_mat = r_pose.to_matrix();
                let d_rho = [tan.pose[0], tan.pose[1], tan.pose[2]];
                let d_theta = [tan.pose[3], tan.pose[4], tan.pose[5]];
                let rot_slot = &mut rot[i * 9..(i + 1) * 9];
                rot_jvp_flat(&r_mat, &d_theta, rot_slot);
                let dt = r_pose.act(&d_rho);
                if !all_finite(rot_slot) || !all_finite(&dt) {
                    return Err(CoreLieError::NumericalOverflow);
                }
                trans.extend_from_slice(&dt);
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
    let knots_owned = snapshot_slice(as_c_slice_1d(&knots, "knots")?).map_err(lie_err_to_py)?;
    let (_n_ctrl, ctrl_slice) = as_c_slice_2d(&ctrl_q, 4, "ctrl_q")?;
    let ctrl_owned = snapshot_slice(ctrl_slice).map_err(lie_err_to_py)?;
    let params_owned = snapshot_slice(as_c_slice_1d(&params, "params")?).map_err(lie_err_to_py)?;

    let csr = py
        .detach(move || -> Result<lieflow_core::CsrMatrix, CoreLieError> {
            let poses = parse_so3_slice(&ctrl_owned)?;
            let spline = SO3Spline::new(degree, knots_owned, poses)?;
            spline.jet_jacobian_csr(&params_owned, order)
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
#[pyo3(signature=(degree,knots,ctrl_qt,params,order,*,split=false))]
fn se3_jet_jacobian_csr<'py>(
    py: Python<'py>,
    degree: usize,
    knots: PyReadonlyArray1<'py, f64>,
    ctrl_qt: PyReadonlyArray2<'py, f64>,
    params: PyReadonlyArray1<'py, f64>,
    order: usize,
    split: bool,
) -> PyResult<CsrOut<'py>> {
    let knots_owned = snapshot_slice(as_c_slice_1d(&knots, "knots")?).map_err(lie_err_to_py)?;
    let (_n_ctrl, ctrl_slice) = as_c_slice_2d(&ctrl_qt, 7, "ctrl_qt")?;
    let ctrl_owned = snapshot_slice(ctrl_slice).map_err(lie_err_to_py)?;
    let params_owned = snapshot_slice(as_c_slice_1d(&params, "params")?).map_err(lie_err_to_py)?;

    let csr = py
        .detach(move || -> Result<lieflow_core::CsrMatrix, CoreLieError> {
            let poses = parse_se3_slice(&ctrl_owned)?;
            if split {
                return lieflow_core::SplitSE3Spline::new(degree, knots_owned, poses)?
                    .jet_jacobian_csr(&params_owned, order);
            }
            let spline = SE3Spline::new(degree, knots_owned, poses)?;
            spline.jet_jacobian_csr(&params_owned, order)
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
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    #[cfg(feature = "cuda")]
    {
        m.add_function(wrap_pyfunction!(
            lieflow_cuda::tensors::_cuda_group_log_tensors,
            m
        )?)?;
        m.add_function(wrap_pyfunction!(
            lieflow_cuda::tensors::_cuda_group_tensors,
            m
        )?)?;
        use lieflow_cuda::tensors::{
            _cuda_launch_backward_tensors, _cuda_launch_forward_tensors, _cuda_prewarm,
        };
        m.add_function(wrap_pyfunction!(
            lieflow_cuda::tensors::_cuda_r3_tensors,
            m
        )?)?;
        #[cfg(target_os = "linux")]
        m.add_function(wrap_pyfunction!(
            lieflow_cuda::tensors::_cuda_xla_ffi_targets,
            m
        )?)?;
        m.add_function(wrap_pyfunction!(_cuda_prewarm, m)?)?;
        m.add_function(wrap_pyfunction!(_cuda_launch_forward_tensors, m)?)?;
        m.add_function(wrap_pyfunction!(_cuda_launch_backward_tensors, m)?)?;
    }
    register_exceptions(py, m)?;
    m.add_function(wrap_pyfunction!(so3_exp, m)?)?;
    m.add_function(wrap_pyfunction!(so3_log, m)?)?;
    m.add_function(wrap_pyfunction!(so3_from_matrix, m)?)?;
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
    m.add_function(wrap_pyfunction!(fit_py::fit_so3_lsq, m)?)?;
    m.add_function(wrap_pyfunction!(fit_py::fit_batch, m)?)?;
    m.add_function(wrap_pyfunction!(fit_py::fit_se3_lsq, m)?)?;
    Ok(())
}
