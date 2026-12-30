use lieflow_core::{FitOptions, LieError as CoreLieError, SE3Spline, SO3Spline};
use numpy::{PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

use crate::convert::{
    as_c_slice_1d, as_c_slice_2d, checked_mul_len, lie_err_to_py, parse_se3_slice, parse_so3_slice,
    snapshot_slice, try_with_capacity, vec_to_pyarray2,
};

fn check_pins(missing: bool, start: usize, end: usize) -> PyResult<()> {
    if missing && (start > 1 || end > 1) {
        return Err(crate::convert::domain_err("pin_start > 1 or pin_end > 1 requires explicit initial_ctrl to define pinned boundary derivatives; omit initial_ctrl only for pin_start <= 1 and pin_end <= 1"));
    }
    Ok(())
}

fn restore_pins(ctrl: &mut [f64], source: &[f64], width: usize, start: usize, end: usize) {
    let first = start * width;
    let last = end * width;
    let offset = ctrl.len() - last;
    ctrl[..first].copy_from_slice(&source[..first]);
    ctrl[offset..].copy_from_slice(&source[source.len() - last..]);
}

type FitPyOut<'py> = (Bound<'py, PyArray2<f64>>, usize, f64, f64, f64, f64, bool);

struct FitBuffers {
    ctrl_flat: Vec<f64>,
    n_ctrl: usize,
    iterations: usize,
    initial_cost: f64,
    final_cost: f64,
    max_residual_norm: f64,
    grad_norm: f64,
    converged: bool,
}

#[pyfunction]
#[pyo3(signature = (
    degree,
    knots,
    params,
    target_poses,
    initial_ctrl=None,
    sample_weights=None,
    pin_start=0,
    pin_end=0,
    initial_damping=1e-6,
    smoothness_weight=0.0,
    max_iters=50,
    grad_tol=1e-10,
    step_tol=1e-12,
    rel_cost_tol=1e-12,
))]
#[allow(clippy::too_many_arguments)]
pub fn fit_so3_lsq<'py>(
    py: Python<'py>,
    degree: usize,
    knots: PyReadonlyArray1<'py, f64>,
    params: PyReadonlyArray1<'py, f64>,
    target_poses: PyReadonlyArray2<'py, f64>,
    initial_ctrl: Option<PyReadonlyArray2<'py, f64>>,
    sample_weights: Option<PyReadonlyArray1<'py, f64>>,
    pin_start: usize,
    pin_end: usize,
    initial_damping: f64,
    smoothness_weight: f64,
    max_iters: usize,
    grad_tol: f64,
    step_tol: f64,
    rel_cost_tol: f64,
) -> PyResult<FitPyOut<'py>> {
    let knots_owned = snapshot_slice(as_c_slice_1d(&knots, "knots")?).map_err(lie_err_to_py)?;
    let params_owned = snapshot_slice(as_c_slice_1d(&params, "params")?).map_err(lie_err_to_py)?;
    let (_m_targets, targets_slice) = as_c_slice_2d(&target_poses, 4, "target_poses")?;
    let targets_owned = snapshot_slice(targets_slice).map_err(lie_err_to_py)?;
    check_pins(initial_ctrl.is_none(), pin_start, pin_end)?;
    let init_owned = match initial_ctrl {
        Some(ref arr) => {
            let (_n_init, slice) = as_c_slice_2d(arr, 4, "initial_ctrl")?;
            Some(snapshot_slice(slice).map_err(lie_err_to_py)?)
        }
        None => None,
    };
    let weights_owned = match sample_weights {
        Some(ref arr) => {
            let slice = as_c_slice_1d(arr, "sample_weights")?;
            Some(snapshot_slice(slice).map_err(lie_err_to_py)?)
        }
        None => None,
    };

    let options = FitOptions {
        pin_start,
        pin_end,
        initial_damping,
        smoothness_weight,
        max_iters,
        grad_tol,
        step_tol,
        rel_cost_tol,
    };

    let out = py
        .detach(move || -> Result<FitBuffers, CoreLieError> {
            let targets = parse_so3_slice(&targets_owned)?;
            let init_poses = match init_owned.as_deref() {
                Some(flat) => Some(parse_so3_slice(flat)?),
                None => None,
            };
            let res = SO3Spline::fit_lsq(
                degree,
                knots_owned,
                &params_owned,
                &targets,
                init_poses.as_deref(),
                weights_owned.as_deref(),
                options,
            )?;
            let n_ctrl = res.spline.num_control_poses();
            let total_elems = checked_mul_len(n_ctrl, 4)?;
            let mut ctrl_flat = try_with_capacity(total_elems)?;
            for pose in res.spline.control_poses() {
                ctrl_flat.extend_from_slice(&pose.quaternion());
            }
            restore_pins(
                &mut ctrl_flat,
                init_owned.as_deref().unwrap_or(&targets_owned),
                4,
                pin_start,
                pin_end,
            );
            Ok(FitBuffers {
                ctrl_flat,
                n_ctrl,
                iterations: res.iterations,
                initial_cost: res.initial_cost,
                final_cost: res.final_cost,
                max_residual_norm: res.max_residual_norm,
                grad_norm: res.grad_norm,
                converged: res.converged,
            })
        })
        .map_err(lie_err_to_py)?;

    Ok((
        vec_to_pyarray2(py, out.ctrl_flat, out.n_ctrl, 4)?,
        out.iterations,
        out.initial_cost,
        out.final_cost,
        out.max_residual_norm,
        out.grad_norm,
        out.converged,
    ))
}

#[pyfunction]
#[pyo3(signature = (
    degree,
    knots,
    params,
    target_poses,
    initial_ctrl=None,
    sample_weights=None,
    pin_start=0,
    pin_end=0,
    initial_damping=1e-6,
    smoothness_weight=0.0,
    max_iters=50,
    grad_tol=1e-10,
    step_tol=1e-12,
    rel_cost_tol=1e-12, *,split=false,
))]
#[allow(clippy::too_many_arguments)]
pub fn fit_se3_lsq<'py>(
    py: Python<'py>,
    degree: usize,
    knots: PyReadonlyArray1<'py, f64>,
    params: PyReadonlyArray1<'py, f64>,
    target_poses: PyReadonlyArray2<'py, f64>,
    initial_ctrl: Option<PyReadonlyArray2<'py, f64>>,
    sample_weights: Option<PyReadonlyArray1<'py, f64>>,
    pin_start: usize,
    pin_end: usize,
    initial_damping: f64,
    smoothness_weight: f64,
    max_iters: usize,
    grad_tol: f64,
    step_tol: f64,
    rel_cost_tol: f64,
    split: bool,
) -> PyResult<FitPyOut<'py>> {
    let knots_owned = snapshot_slice(as_c_slice_1d(&knots, "knots")?).map_err(lie_err_to_py)?;
    let params_owned = snapshot_slice(as_c_slice_1d(&params, "params")?).map_err(lie_err_to_py)?;
    let (_m_targets, targets_slice) = as_c_slice_2d(&target_poses, 7, "target_poses")?;
    let targets_owned = snapshot_slice(targets_slice).map_err(lie_err_to_py)?;
    check_pins(initial_ctrl.is_none(), pin_start, pin_end)?;
    let init_owned = match initial_ctrl {
        Some(ref arr) => {
            let (_n_init, slice) = as_c_slice_2d(arr, 7, "initial_ctrl")?;
            Some(snapshot_slice(slice).map_err(lie_err_to_py)?)
        }
        None => None,
    };
    let weights_owned = match sample_weights {
        Some(ref arr) => {
            let slice = as_c_slice_1d(arr, "sample_weights")?;
            Some(snapshot_slice(slice).map_err(lie_err_to_py)?)
        }
        None => None,
    };

    let options = FitOptions {
        pin_start,
        pin_end,
        initial_damping,
        smoothness_weight,
        max_iters,
        grad_tol,
        step_tol,
        rel_cost_tol,
    };

    let out = py
        .detach(move || -> Result<FitBuffers, CoreLieError> {
            let targets = parse_se3_slice(&targets_owned)?;
            let init_poses = match init_owned.as_deref() {
                Some(flat) => Some(parse_se3_slice(flat)?),
                None => None,
            };
            macro_rules! solve {
                ($ty:ty) => {{
                    let res = <$ty>::fit_lsq(
                        degree,
                        knots_owned,
                        &params_owned,
                        &targets,
                        init_poses.as_deref(),
                        weights_owned.as_deref(),
                        options,
                    )?;
                    (
                        res.spline.control_poses().to_owned(),
                        res.iterations,
                        res.initial_cost,
                        res.final_cost,
                        res.max_residual_norm,
                        res.grad_norm,
                        res.converged,
                    )
                }};
            }
            let (
                controls,
                iterations,
                initial_cost,
                final_cost,
                max_residual_norm,
                grad_norm,
                converged,
            ) = if split {
                solve!(lieflow_core::SplitSE3Spline)
            } else {
                solve!(SE3Spline)
            };
            let n_ctrl = controls.len();
            let total_elems = checked_mul_len(n_ctrl, 7)?;
            let mut ctrl_flat = try_with_capacity(total_elems)?;
            for pose in &controls {
                ctrl_flat.extend_from_slice(&pose.rotation().quaternion());
                ctrl_flat.extend_from_slice(&pose.translation());
            }
            restore_pins(
                &mut ctrl_flat,
                init_owned.as_deref().unwrap_or(&targets_owned),
                7,
                pin_start,
                pin_end,
            );
            Ok(FitBuffers {
                ctrl_flat,
                n_ctrl,
                iterations,
                initial_cost,
                final_cost,
                max_residual_norm,
                grad_norm,
                converged,
            })
        })
        .map_err(lie_err_to_py)?;

    Ok((
        vec_to_pyarray2(py, out.ctrl_flat, out.n_ctrl, 7)?,
        out.iterations,
        out.initial_cost,
        out.final_cost,
        out.max_residual_norm,
        out.grad_norm,
        out.converged,
    ))
}

type BatchArrays = (Vec<f64>, Vec<bool>, Vec<i64>, Vec<f64>, Vec<f64>);

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature=(kind,degree,knots,params,poses,initial,weights,pin_start,pin_end,initial_damping,smoothness_weight,max_iters,grad_tol,step_tol,rel_cost_tol))]
pub fn fit_batch(
    py: Python<'_>,
    kind: u8,
    degree: usize,
    knots: PyReadonlyArray1<'_, f64>,
    params: PyReadonlyArray1<'_, f64>,
    poses: numpy::PyReadonlyArray3<'_, f64>,
    initial: Option<numpy::PyReadonlyArray3<'_, f64>>,
    weights: Option<PyReadonlyArray1<'_, f64>>,
    pin_start: usize,
    pin_end: usize,
    initial_damping: f64,
    smoothness_weight: f64,
    max_iters: usize,
    grad_tol: f64,
    step_tol: f64,
    rel_cost_tol: f64,
) -> PyResult<BatchArrays> {
    use crate::convert::{as_c_slice_3d, domain_err};
    let snapshot = |v: &[f64]| snapshot_slice(v).map_err(lie_err_to_py);
    let k = snapshot(as_c_slice_1d(&knots, "knots")?)?;
    let u = snapshot(as_c_slice_1d(&params, "params")?)?;
    let n = k.len().saturating_sub(degree).saturating_sub(1);
    let width = match kind {
        0 => 4,
        1 | 2 => 7,
        _ => return Err(domain_err("invalid fit kind")),
    };
    let (b, data) = as_c_slice_3d(&poses, u.len(), width, "poses")?;
    let data = snapshot(data)?;
    check_pins(initial.is_none(), pin_start, pin_end)?;
    let init = if let Some(a) = initial {
        let (count, x) = as_c_slice_3d(&a, n, width, "init_ctrl")?;
        if count != b {
            return Err(domain_err("init_ctrl batch mismatch"));
        }
        Some(snapshot(x)?)
    } else {
        None
    };
    let weights = weights
        .as_ref()
        .map(|a| snapshot(as_c_slice_1d(a, "weights")?))
        .transpose()?;
    let options = FitOptions {
        pin_start,
        pin_end,
        initial_damping,
        smoothness_weight,
        max_iters,
        grad_tol,
        step_tol,
        rel_cost_tol,
    };
    py.detach(move || -> Result<BatchArrays, CoreLieError> {
        let mut ctrl = try_with_capacity(checked_mul_len(checked_mul_len(b, n)?, width)?)?;
        let mut flags = try_with_capacity(b)?;
        let mut steps = try_with_capacity(b)?;
        let mut costs = try_with_capacity(b)?;
        let mut norms = try_with_capacity(b)?;
        macro_rules! solve {
            ($s:ty,$parse:ident,$encode:expr) => {{
                let targets = $parse(&data)?;
                let initial = init.as_deref().map($parse).transpose()?;
                let fits = <$s>::fit_lsq_batch(
                    degree,
                    &k,
                    &u,
                    &targets,
                    initial.as_deref(),
                    weights.as_deref(),
                    options,
                )?;
                for fit in fits {
                    let offset = ctrl.len();
                    for pose in fit.spline.control_poses() {
                        ($encode)(&mut ctrl, pose);
                    }
                    let source = if let Some(raw) = &init {
                        &raw[offset..ctrl.len()]
                    } else {
                        let stride = u.len() * width;
                        let begin = flags.len() * stride;
                        &data[begin..begin + stride]
                    };
                    restore_pins(&mut ctrl[offset..], source, width, pin_start, pin_end);
                    flags.push(fit.converged);
                    steps.push(
                        i64::try_from(fit.iterations)
                            .map_err(|_| CoreLieError::NumericalOverflow)?,
                    );
                    costs.push(fit.final_cost);
                    norms.push(fit.grad_norm);
                }
            }};
        }
        let encode = |v: &mut Vec<f64>, p: &lieflow_core::SE3| {
            v.extend_from_slice(&p.rotation().quaternion());
            v.extend_from_slice(&p.translation());
        };
        match kind {
            0 => solve!(
                SO3Spline,
                parse_so3_slice,
                |v: &mut Vec<f64>, p: &lieflow_core::SO3| v.extend_from_slice(&p.quaternion())
            ),
            1 => solve!(SE3Spline, parse_se3_slice, encode),
            _ => solve!(lieflow_core::SplitSE3Spline, parse_se3_slice, encode),
        }
        Ok((ctrl, flags, steps, costs, norms))
    })
    .map_err(lie_err_to_py)
}
