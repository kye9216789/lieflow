use lieflow_core::{BasisError as CoreBasisError, LieError as CoreLieError, SE3, SO3};
use numpy::{
    PyArray, PyArray1, PyArray2, PyArray3, PyArrayDyn, PyArrayMethods, PyReadonlyArray1,
    PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

create_exception!(lieflow._core, LieError, PyValueError);
create_exception!(lieflow._core, DomainError, LieError);
create_exception!(lieflow._core, SingularityError, LieError);
create_exception!(lieflow._core, NumericalOverflowError, LieError);
create_exception!(lieflow._core, ConvergenceError, LieError);
create_exception!(lieflow._core, BasisError, LieError);

pub fn register_exceptions(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("LieFlowError", py.get_type::<LieError>())?;
    m.add("ConvergenceError", py.get_type::<ConvergenceError>())?;
    m.add("LieError", py.get_type::<LieError>())?;
    m.add("DomainError", py.get_type::<DomainError>())?;
    m.add("SingularityError", py.get_type::<SingularityError>())?;
    m.add(
        "NumericalOverflowError",
        py.get_type::<NumericalOverflowError>(),
    )?;
    m.add("BasisError", py.get_type::<BasisError>())?;
    Ok(())
}

pub fn domain_err(msg: impl Into<String>) -> PyErr {
    DomainError::new_err(msg.into())
}

pub fn basis_err_to_py(err: CoreBasisError) -> PyErr {
    BasisError::new_err(err.to_string())
}

pub fn lie_err_to_py(err: CoreLieError) -> PyErr {
    match err {
        CoreLieError::JacobianSingularity { .. } => SingularityError::new_err(err.to_string()),
        CoreLieError::NumericalOverflow => NumericalOverflowError::new_err(err.to_string()),
        CoreLieError::Basis(inner) => basis_err_to_py(inner),
        CoreLieError::NonFiniteInput
        | CoreLieError::ZeroNormQuaternion
        | CoreLieError::InvalidRotationMatrix { .. }
        | CoreLieError::InvalidTransformMatrix
        | CoreLieError::DimensionMismatch { .. }
        | CoreLieError::InvalidDomain
        | CoreLieError::InvalidDegree { .. }
        | CoreLieError::InsufficientControlPoses { .. }
        | CoreLieError::InvalidKnotVector
        | CoreLieError::ParameterOutOfRange { .. }
        | CoreLieError::OutputBufferTooSmall { .. } => DomainError::new_err(err.to_string()),
        other => LieError::new_err(other.to_string()),
    }
}

pub fn checked_mul_len(count: usize, stride: usize) -> Result<usize, CoreLieError> {
    count
        .checked_mul(stride)
        .ok_or(CoreLieError::NumericalOverflow)
}

pub fn try_with_capacity<T>(cap: usize) -> Result<Vec<T>, CoreLieError> {
    let mut out = Vec::new();
    out.try_reserve_exact(cap)
        .map_err(|_| CoreLieError::NumericalOverflow)?;
    Ok(out)
}

pub fn try_alloc_vec<T: Clone>(len: usize, val: T) -> Result<Vec<T>, CoreLieError> {
    let mut out = try_with_capacity(len)?;
    out.resize(len, val);
    Ok(out)
}

pub fn snapshot_slice(slice: &[f64]) -> Result<Vec<f64>, CoreLieError> {
    let mut out = try_with_capacity(slice.len())?;
    out.extend_from_slice(slice);
    Ok(out)
}

#[allow(clippy::disallowed_methods)]
pub fn as_c_slice_1d<'a>(arr: &'a PyReadonlyArray1<'_, f64>, name: &str) -> PyResult<&'a [f64]> {
    if !arr.is_c_contiguous() {
        return Err(domain_err(format!("{name} must be C-contiguous")));
    }
    arr.as_slice()
        .map_err(|e| domain_err(format!("{name} is not contiguous: {e}")))
}

#[allow(clippy::disallowed_methods)]
pub fn as_c_slice_2d<'a>(
    arr: &'a PyReadonlyArray2<'_, f64>,
    expected_cols: usize,
    name: &str,
) -> PyResult<(usize, &'a [f64])> {
    if !arr.is_c_contiguous() {
        return Err(domain_err(format!("{name} must be C-contiguous")));
    }
    let shape = arr.shape();
    if shape[1] != expected_cols {
        return Err(domain_err(format!(
            "{name} must have shape (N, {expected_cols}), got ({}, {})",
            shape[0], shape[1]
        )));
    }
    let slice = arr
        .as_slice()
        .map_err(|e| domain_err(format!("{name} is not contiguous: {e}")))?;
    Ok((shape[0], slice))
}

#[allow(clippy::disallowed_methods)]
pub fn as_c_slice_3d<'a>(
    arr: &'a PyReadonlyArray3<'_, f64>,
    expected_d1: usize,
    expected_d2: usize,
    name: &str,
) -> PyResult<(usize, &'a [f64])> {
    if !arr.is_c_contiguous() {
        return Err(domain_err(format!("{name} must be C-contiguous")));
    }
    let shape = arr.shape();
    if shape[1] != expected_d1 || shape[2] != expected_d2 {
        return Err(domain_err(format!(
            "{name} must have shape (M, {expected_d1}, {expected_d2}), got ({}, {}, {})",
            shape[0], shape[1], shape[2]
        )));
    }
    let slice = arr
        .as_slice()
        .map_err(|e| domain_err(format!("{name} is not contiguous: {e}")))?;
    Ok((shape[0], slice))
}

#[allow(clippy::disallowed_methods)]
pub fn as_c_slice_dyn_last<'a>(
    arr: &'a PyReadonlyArrayDyn<'_, f64>,
    expected_last: usize,
    name: &str,
) -> PyResult<(Vec<usize>, &'a [f64])> {
    if !arr.is_c_contiguous() {
        return Err(domain_err(format!("{name} must be C-contiguous")));
    }
    let shape = arr.shape();
    if shape.is_empty() || *shape.last().unwrap_or(&0) != expected_last {
        return Err(domain_err(format!(
            "{name} must have trailing dimension {expected_last}, got shape {shape:?}"
        )));
    }
    let slice = arr
        .as_slice()
        .map_err(|e| domain_err(format!("{name} is not contiguous: {e}")))?;
    Ok((shape[..shape.len() - 1].to_vec(), slice))
}

pub fn vec_to_pyarray1<'py, T: numpy::Element>(
    py: Python<'py>,
    data: Vec<T>,
) -> Bound<'py, PyArray1<T>> {
    PyArray1::from_vec(py, data)
}

pub fn vec_to_pyarray2<'py>(
    py: Python<'py>,
    data: Vec<f64>,
    rows: usize,
    cols: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    PyArray1::from_vec(py, data)
        .reshape([rows, cols])
        .map_err(|e| domain_err(format!("failed to reshape array to ({rows}, {cols}): {e}")))
}

pub fn vec_to_pyarray3<'py>(
    py: Python<'py>,
    data: Vec<f64>,
    d0: usize,
    d1: usize,
    d2: usize,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    PyArray1::from_vec(py, data)
        .reshape([d0, d1, d2])
        .map_err(|e| {
            domain_err(format!(
                "failed to reshape array to ({d0}, {d1}, {d2}): {e}"
            ))
        })
}

pub fn vec_to_pyarray_dyn<'py>(
    py: Python<'py>,
    data: Vec<f64>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    PyArray::from_vec(py, data)
        .reshape(shape)
        .map_err(|e| domain_err(format!("failed to reshape array to {shape:?}: {e}")))
}

pub fn parse_so3_slice(flat: &[f64]) -> Result<Vec<SO3>, CoreLieError> {
    let n = flat.len() / 4;
    let mut poses = try_with_capacity(n)?;
    for chunk in flat.chunks_exact(4) {
        poses.push(SO3::from_quaternion(
            chunk[0], chunk[1], chunk[2], chunk[3],
        )?);
    }
    Ok(poses)
}

pub fn parse_se3_slice(flat: &[f64]) -> Result<Vec<SE3>, CoreLieError> {
    let n = flat.len() / 7;
    let mut poses = try_with_capacity(n)?;
    for chunk in flat.chunks_exact(7) {
        let rot = SO3::from_quaternion(chunk[0], chunk[1], chunk[2], chunk[3])?;
        poses.push(SE3::from_rot_trans(rot, [chunk[4], chunk[5], chunk[6]])?);
    }
    Ok(poses)
}

pub fn retract_so3_ctrl(base_flat: &[f64], delta_flat: &[f64]) -> Result<Vec<SO3>, CoreLieError> {
    let n = base_flat.len() / 4;
    let mut poses = try_with_capacity(n)?;
    for (b, d) in base_flat.chunks_exact(4).zip(delta_flat.chunks_exact(3)) {
        let q = SO3::from_quaternion(b[0], b[1], b[2], b[3])?;
        poses.push(q.rplus(&[d[0], d[1], d[2]])?);
    }
    Ok(poses)
}

pub fn retract_se3_ctrl(base_flat: &[f64], delta_flat: &[f64]) -> Result<Vec<SE3>, CoreLieError> {
    let n = base_flat.len() / 7;
    let mut poses = try_with_capacity(n)?;
    for (b, d) in base_flat.chunks_exact(7).zip(delta_flat.chunks_exact(6)) {
        let rot = SO3::from_quaternion(b[0], b[1], b[2], b[3])?;
        let base = SE3::from_rot_trans(rot, [b[4], b[5], b[6]])?;
        poses.push(base.rplus(&[d[0], d[1], d[2], d[3], d[4], d[5]])?);
    }
    Ok(poses)
}

#[inline]
pub fn all_finite(slice: &[f64]) -> bool {
    slice.iter().all(|v| v.is_finite())
}

#[inline]
pub fn mat_mul_vec<const D: usize>(m: &[[f64; D]; D], v: &[f64; D]) -> [f64; D] {
    let mut out = [0.0; D];
    for (row, dst) in m.iter().zip(out.iter_mut()) {
        let mut s = 0.0;
        for (&a, &b) in row.iter().zip(v.iter()) {
            s += a * b;
        }
        *dst = s;
    }
    out
}

#[inline]
pub fn mat_transpose_mul_vec<const D: usize>(m: &[[f64; D]; D], v: &[f64; D]) -> [f64; D] {
    let mut out = [0.0; D];
    for (j, dst) in out.iter_mut().enumerate() {
        let mut s = 0.0;
        for (row, &vi) in m.iter().zip(v.iter()) {
            s += row[j] * vi;
        }
        *dst = s;
    }
    out
}

#[inline]
pub fn rot_cotangent_to_body(r: &[[f64; 3]; 3], bar_r: &[f64]) -> [f64; 3] {
    let mut m = [[0.0; 3]; 3];
    for (k, m_row) in m.iter_mut().enumerate() {
        for (j, dst) in m_row.iter_mut().enumerate() {
            *dst = r[0][k] * bar_r[j] + r[1][k] * bar_r[3 + j] + r[2][k] * bar_r[6 + j];
        }
    }
    [m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1]]
}

#[inline]
pub fn rot_jvp_flat(r: &[[f64; 3]; 3], d_theta: &[f64; 3], dst: &mut [f64]) {
    for i in 0..3 {
        dst[i * 3] = r[i][1] * d_theta[2] - r[i][2] * d_theta[1];
        dst[i * 3 + 1] = -r[i][0] * d_theta[2] + r[i][2] * d_theta[0];
        dst[i * 3 + 2] = r[i][0] * d_theta[1] - r[i][1] * d_theta[0];
    }
}

#[inline]
pub fn write_mat3_flat(r: &[[f64; 3]; 3], dst: &mut [f64]) {
    dst[0] = r[0][0];
    dst[1] = r[0][1];
    dst[2] = r[0][2];
    dst[3] = r[1][0];
    dst[4] = r[1][1];
    dst[5] = r[1][2];
    dst[6] = r[2][0];
    dst[7] = r[2][1];
    dst[8] = r[2][2];
}
