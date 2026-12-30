use rtgeomdl_basis::knot::greville_abscissae;
use rtgeomdl_basis::Side;

use crate::diff::la::{
    mat_all_finite, mat_mul, mat_transpose_mul_vec, vec_all_finite, vec_dot, vec_scale, vec_sub,
};
use crate::diff::DiffWorkspace;
use crate::error::LieError;
use crate::fit::{FitOptions, FitResult};
use crate::lie::se3::SE3;
use crate::lie::so3::SO3;
use crate::linalg::solve_spd_dense;
use crate::spline::cumulative::{validate_param_in_domain, validate_spline_inputs};
use crate::spline::{SE3Spline, SO3Spline, SplineWorkspace};

const MIN_DAMPING: f64 = 1e-14;
const MAX_DAMPING: f64 = 1e12;
const INITIAL_FALLBACK_DAMPING: f64 = 1e-12;
const DAMPING_DOWN_FACTOR: f64 = 3.0;
const DAMPING_UP_FACTOR: f64 = 5.0;
const LOW_DAMPING_THRESHOLD: f64 = 1.0;
const ULP_FLOOR_MULTIPLIER: f64 = 8.0;
const ULP_FLOOR_STEP_BOUND: f64 = 1e-3;

pub(crate) trait FitGroup<const D: usize>: Copy {
    type Spline: Clone;

    fn rminus(lhs: &Self, rhs: &Self) -> Result<[f64; D], LieError>;
    fn rplus(base: &Self, delta: &[f64; D]) -> Result<Self, LieError>;
    fn left_jacobian_inv(v: &[f64; D]) -> Result<[[f64; D]; D], LieError>;
    fn right_jacobian_inv(v: &[f64; D]) -> Result<[[f64; D]; D], LieError>;
    fn new_spline(
        degree: usize,
        knots: Vec<f64>,
        ctrl: Vec<Self>,
    ) -> Result<Self::Spline, LieError>;
    fn set_control_poses(spline: &mut Self::Spline, ctrl: &[Self]) -> Result<(), LieError>;
    fn relative_twists(spline: &Self::Spline) -> &[[f64; D]];
    fn eval_pose_with_workspace(
        spline: &Self::Spline,
        u: f64,
        ws: &mut SplineWorkspace<'_>,
    ) -> Result<Self, LieError>;
    fn pose_jacobian_active_with_workspace_into(
        spline: &Self::Spline,
        u: f64,
        jac_active: &mut [[[f64; D]; D]],
        ws: &mut DiffWorkspace<'_>,
    ) -> Result<(Self, usize), LieError>;
}

impl FitGroup<3> for SO3 {
    type Spline = SO3Spline;

    #[inline]
    fn rminus(lhs: &Self, rhs: &Self) -> Result<[f64; 3], LieError> {
        Ok(lhs.rminus(rhs))
    }

    #[inline]
    fn rplus(base: &Self, delta: &[f64; 3]) -> Result<Self, LieError> {
        base.rplus(delta)
    }

    #[inline]
    fn left_jacobian_inv(v: &[f64; 3]) -> Result<[[f64; 3]; 3], LieError> {
        SO3::left_jacobian_inv(v)
    }

    #[inline]
    fn right_jacobian_inv(v: &[f64; 3]) -> Result<[[f64; 3]; 3], LieError> {
        SO3::right_jacobian_inv(v)
    }

    fn new_spline(
        degree: usize,
        knots: Vec<f64>,
        ctrl: Vec<Self>,
    ) -> Result<Self::Spline, LieError> {
        SO3Spline::new(degree, knots, ctrl)
    }

    fn set_control_poses(spline: &mut Self::Spline, ctrl: &[Self]) -> Result<(), LieError> {
        spline.set_control_poses(ctrl)
    }

    #[inline]
    fn relative_twists(spline: &Self::Spline) -> &[[f64; 3]] {
        spline.relative_twists()
    }

    #[inline]
    fn eval_pose_with_workspace(
        spline: &Self::Spline,
        u: f64,
        ws: &mut SplineWorkspace<'_>,
    ) -> Result<Self, LieError> {
        spline.eval_with_workspace(u, ws)
    }

    #[inline]
    fn pose_jacobian_active_with_workspace_into(
        spline: &Self::Spline,
        u: f64,
        jac_active: &mut [[[f64; 3]; 3]],
        ws: &mut DiffWorkspace<'_>,
    ) -> Result<(Self, usize), LieError> {
        let (pose, first, _) =
            spline.pose_jacobian_active_with_workspace_into(u, Side::Right, jac_active, ws)?;
        Ok((pose, first))
    }
}

impl FitGroup<6> for SE3 {
    type Spline = SE3Spline;

    #[inline]
    fn rminus(lhs: &Self, rhs: &Self) -> Result<[f64; 6], LieError> {
        lhs.rminus(rhs)
    }

    #[inline]
    fn rplus(base: &Self, delta: &[f64; 6]) -> Result<Self, LieError> {
        base.rplus(delta)
    }

    #[inline]
    fn left_jacobian_inv(v: &[f64; 6]) -> Result<[[f64; 6]; 6], LieError> {
        SE3::left_jacobian_inv(v)
    }

    #[inline]
    fn right_jacobian_inv(v: &[f64; 6]) -> Result<[[f64; 6]; 6], LieError> {
        SE3::right_jacobian_inv(v)
    }

    fn new_spline(
        degree: usize,
        knots: Vec<f64>,
        ctrl: Vec<Self>,
    ) -> Result<Self::Spline, LieError> {
        SE3Spline::new(degree, knots, ctrl)
    }

    fn set_control_poses(spline: &mut Self::Spline, ctrl: &[Self]) -> Result<(), LieError> {
        spline.set_control_poses(ctrl)
    }

    #[inline]
    fn relative_twists(spline: &Self::Spline) -> &[[f64; 6]] {
        spline.relative_twists()
    }

    #[inline]
    fn eval_pose_with_workspace(
        spline: &Self::Spline,
        u: f64,
        ws: &mut SplineWorkspace<'_>,
    ) -> Result<Self, LieError> {
        spline.eval_with_workspace(u, ws)
    }

    #[inline]
    fn pose_jacobian_active_with_workspace_into(
        spline: &Self::Spline,
        u: f64,
        jac_active: &mut [[[f64; 6]; 6]],
        ws: &mut DiffWorkspace<'_>,
    ) -> Result<(Self, usize), LieError> {
        let (pose, first, _) =
            spline.pose_jacobian_active_with_workspace_into(u, Side::Right, jac_active, ws)?;
        Ok((pose, first))
    }
}

#[inline]
fn vec_norm<const D: usize>(v: &[f64; D]) -> f64 {
    vec_dot(v, v).sqrt()
}

#[inline]
fn inf_norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()))
}

#[inline]
fn l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|&x| x * x).sum::<f64>().sqrt()
}

#[inline]
fn mat_neg_sum<const D: usize>(a: &[[f64; D]; D], b: &[[f64; D]; D]) -> [[f64; D]; D] {
    let mut out = [[0.0; D]; D];
    for i in 0..D {
        for j in 0..D {
            out[i][j] = -(a[i][j] + b[i][j]);
        }
    }
    out
}

#[inline]
fn accumulate_lower_block<const D: usize>(
    h_mat: &mut [f64],
    n_vars: usize,
    fa: usize,
    fb: usize,
    weight: f64,
    ja: &[[f64; D]; D],
    jb: &[[f64; D]; D],
) {
    let row_base = fa * D;
    let col_base = fb * D;
    for r in 0..D {
        let global_r = row_base + r;
        let row_off = global_r * n_vars;
        let max_c = if fa == fb { r + 1 } else { D };
        for c in 0..max_c {
            let mut acc = 0.0;
            for k in 0..D {
                acc += ja[k][r] * jb[k][c];
            }
            h_mat[row_off + col_base + c] += weight * acc;
        }
    }
}

pub(super) fn validate_fit_inputs(
    degree: usize,
    knots: &[f64],
    params: &[f64],
    num_targets: usize,
    initial_ctrl_len: Option<usize>,
    sample_weights: Option<&[f64]>,
    options: FitOptions,
) -> Result<usize, LieError> {
    if degree == 0 {
        return Err(LieError::InvalidDegree { degree });
    }
    let min_ctrl = degree
        .checked_add(1)
        .ok_or(LieError::InvalidDegree { degree })?;
    if knots.len() <= min_ctrl {
        return Err(LieError::InvalidKnotVector);
    }
    let num_ctrl = knots.len() - min_ctrl;
    let domain = validate_spline_inputs(degree, knots, num_ctrl)?;

    if params.len() != num_targets {
        return Err(LieError::DimensionMismatch {
            expected: params.len(),
            actual: num_targets,
        });
    }
    if params.is_empty() {
        return Err(LieError::InvalidDomain);
    }
    for &u in params {
        validate_param_in_domain(u, domain)?;
    }

    if let Some(weights) = sample_weights {
        if weights.len() != params.len() {
            return Err(LieError::DimensionMismatch {
                expected: params.len(),
                actual: weights.len(),
            });
        }
        for &w in weights {
            if !w.is_finite() {
                return Err(LieError::NonFiniteInput);
            }
            if w < 0.0 {
                return Err(LieError::InvalidDomain);
            }
        }
    }

    if !options.initial_damping.is_finite()
        || !options.smoothness_weight.is_finite()
        || !options.grad_tol.is_finite()
        || !options.step_tol.is_finite()
        || !options.rel_cost_tol.is_finite()
    {
        return Err(LieError::NonFiniteInput);
    }
    if options.initial_damping < 0.0
        || options.smoothness_weight < 0.0
        || options.grad_tol < 0.0
        || options.step_tol < 0.0
        || options.rel_cost_tol < 0.0
    {
        return Err(LieError::InvalidDomain);
    }

    let pinned_total = options
        .pin_start
        .checked_add(options.pin_end)
        .ok_or(LieError::InvalidDomain)?;
    if pinned_total >= num_ctrl {
        return Err(LieError::InvalidDomain);
    }

    match initial_ctrl_len {
        Some(len) => {
            if len != num_ctrl {
                return Err(LieError::DimensionMismatch {
                    expected: num_ctrl,
                    actual: len,
                });
            }
        }
        None => {
            if options.pin_start > 1 || options.pin_end > 1 {
                return Err(LieError::InvalidDomain);
            }
        }
    }

    Ok(num_ctrl)
}

pub(super) fn default_init_ctrl<G: FitGroup<D>, const D: usize>(
    degree: usize,
    knots: &[f64],
    params: &[f64],
    target_poses: &[G],
) -> Result<Vec<G>, LieError> {
    let greville = greville_abscissae(degree, knots)?;
    let m = params.len();
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| params[a].total_cmp(&params[b]));

    let mut ctrl = Vec::with_capacity(greville.len());
    for &g in &greville {
        let u_first = params[order[0]];
        let u_last = params[order[m - 1]];
        if g <= u_first {
            ctrl.push(target_poses[order[0]]);
        } else if g >= u_last {
            ctrl.push(target_poses[order[m - 1]]);
        } else {
            let pos = order.partition_point(|&idx| params[idx] < g);
            let i1 = order[pos];
            let i0 = order[pos - 1];
            let u0 = params[i0];
            let u1 = params[i1];
            let du = u1 - u0;
            if du <= 0.0 {
                ctrl.push(target_poses[i0]);
            } else {
                let alpha = ((g - u0) / du).clamp(0.0, 1.0);
                let delta = G::rminus(&target_poses[i1], &target_poses[i0])?;
                let scaled = vec_scale(alpha, &delta);
                ctrl.push(G::rplus(&target_poses[i0], &scaled)?);
            }
        }
    }
    Ok(ctrl)
}

fn evaluate_cost<G: FitGroup<D>, const D: usize>(
    spline: &G::Spline,
    params: &[f64],
    target_poses: &[G],
    sample_weights: Option<&[f64]>,
    smoothness_weight: f64,
    ws: &mut SplineWorkspace<'_>,
) -> Result<(f64, f64), LieError> {
    let mut cost = 0.0_f64;
    let mut max_res = 0.0_f64;
    for (idx, (&u, target)) in params.iter().zip(target_poses.iter()).enumerate() {
        let pose = G::eval_pose_with_workspace(spline, u, ws)?;
        let r = G::rminus(&pose, target)?;
        if !vec_all_finite(&r) {
            return Err(LieError::NumericalOverflow);
        }
        let r_norm = vec_norm(&r);
        if r_norm > max_res {
            max_res = r_norm;
        }
        let w = sample_weights.map_or(1.0, |weights| weights[idx]);
        if w > 0.0 {
            cost += 0.5 * w * vec_dot(&r, &r);
        }
    }

    if smoothness_weight > 0.0 {
        let twists = G::relative_twists(spline);
        for pair in twists.windows(2) {
            let diff = vec_sub(&pair[1], &pair[0]);
            cost += 0.5 * smoothness_weight * vec_dot(&diff, &diff);
        }
    }

    if !cost.is_finite() || !max_res.is_finite() {
        return Err(LieError::NumericalOverflow);
    }
    Ok((cost, max_res))
}

#[allow(clippy::too_many_arguments)]
fn assemble_normal_equations<G: FitGroup<D>, const D: usize>(
    spline: &G::Spline,
    params: &[f64],
    target_poses: &[G],
    sample_weights: Option<&[f64]>,
    free_start: usize,
    free_end: usize,
    smoothness_weight: f64,
    jac_pose: &mut [[[f64; D]; D]],
    jac_res: &mut [[[f64; D]; D]],
    ws: &mut DiffWorkspace<'_>,
    h_mat: &mut [f64],
    grad: &mut [f64],
) -> Result<(f64, f64), LieError> {
    let stride = jac_pose.len();
    let n_vars = grad.len();
    h_mat.fill(0.0);
    grad.fill(0.0);

    let mut cost = 0.0_f64;
    let mut max_res = 0.0_f64;

    for (idx, (&u, target)) in params.iter().zip(target_poses.iter()).enumerate() {
        let (pose, first) = G::pose_jacobian_active_with_workspace_into(spline, u, jac_pose, ws)?;
        let r = G::rminus(&pose, target)?;
        if !vec_all_finite(&r) {
            return Err(LieError::NumericalOverflow);
        }
        let r_norm = vec_norm(&r);
        if r_norm > max_res {
            max_res = r_norm;
        }
        let w = sample_weights.map_or(1.0, |weights| weights[idx]);
        if w == 0.0 {
            continue;
        }
        cost += 0.5 * w * vec_dot(&r, &r);

        let jr_inv = G::right_jacobian_inv(&r)?;
        for a in 0..stride {
            let k = first + a;
            if k < free_start || k >= free_end {
                continue;
            }
            let jr = mat_mul(&jr_inv, &jac_pose[a]);
            if !mat_all_finite(&jr) {
                return Err(LieError::NumericalOverflow);
            }
            jac_res[a] = jr;
        }

        for a in 0..stride {
            let ka = first + a;
            if ka < free_start || ka >= free_end {
                continue;
            }
            let fa = ka - free_start;
            let ga = mat_transpose_mul_vec(&jac_res[a], &r);
            for d in 0..D {
                grad[fa * D + d] += w * ga[d];
            }
            for b in 0..=a {
                let kb = first + b;
                if kb < free_start || kb >= free_end {
                    continue;
                }
                let fb = kb - free_start;
                accumulate_lower_block(h_mat, n_vars, fa, fb, w, &jac_res[a], &jac_res[b]);
            }
        }
    }

    if smoothness_weight > 0.0 {
        let twists = G::relative_twists(spline);
        if twists.len() >= 2 {
            let mut prev_jl = G::left_jacobian_inv(&twists[0])?;
            let mut prev_jr = G::right_jacobian_inv(&twists[0])?;
            for j in 0..(twists.len() - 1) {
                let curr_jl = G::left_jacobian_inv(&twists[j + 1])?;
                let curr_jr = G::right_jacobian_inv(&twists[j + 1])?;
                let diff = vec_sub(&twists[j + 1], &twists[j]);
                cost += 0.5 * smoothness_weight * vec_dot(&diff, &diff);

                let blocks = [prev_jl, mat_neg_sum(&curr_jl, &prev_jr), curr_jr];
                for (a, block_a) in blocks.iter().enumerate() {
                    let ka = j + a;
                    if ka < free_start || ka >= free_end {
                        continue;
                    }
                    let fa = ka - free_start;
                    let ga = mat_transpose_mul_vec(block_a, &diff);
                    for d in 0..D {
                        grad[fa * D + d] += smoothness_weight * ga[d];
                    }
                    for (b, block_b) in blocks.iter().enumerate().take(a + 1) {
                        let kb = j + b;
                        if kb < free_start || kb >= free_end {
                            continue;
                        }
                        let fb = kb - free_start;
                        accumulate_lower_block(
                            h_mat,
                            n_vars,
                            fa,
                            fb,
                            smoothness_weight,
                            block_a,
                            block_b,
                        );
                    }
                }

                prev_jl = curr_jl;
                prev_jr = curr_jr;
            }
        }
    }

    if !cost.is_finite()
        || !max_res.is_finite()
        || !grad.iter().all(|v| v.is_finite())
        || !h_mat.iter().all(|v| v.is_finite())
    {
        return Err(LieError::NumericalOverflow);
    }
    Ok((cost, max_res))
}

#[allow(clippy::too_many_arguments)]
fn eval_grad_norm<G: FitGroup<D>, const D: usize>(
    spline: &G::Spline,
    params: &[f64],
    target_poses: &[G],
    sample_weights: Option<&[f64]>,
    free_start: usize,
    free_end: usize,
    smoothness_weight: f64,
    jac_pose: &mut [[[f64; D]; D]],
    ws: &mut DiffWorkspace<'_>,
    grad_buf: &mut [f64],
) -> Result<f64, LieError> {
    let stride = jac_pose.len();
    grad_buf.fill(0.0);

    for (idx, (&u, target)) in params.iter().zip(target_poses.iter()).enumerate() {
        let w = sample_weights.map_or(1.0, |weights| weights[idx]);
        if w == 0.0 {
            continue;
        }
        let (pose, first) = G::pose_jacobian_active_with_workspace_into(spline, u, jac_pose, ws)?;
        let r = G::rminus(&pose, target)?;
        let jr_inv = G::right_jacobian_inv(&r)?;
        for (a, jp) in jac_pose.iter().enumerate().take(stride) {
            let ka = first + a;
            if ka < free_start || ka >= free_end {
                continue;
            }
            let fa = ka - free_start;
            let jr = mat_mul(&jr_inv, jp);
            let ga = mat_transpose_mul_vec(&jr, &r);
            for d in 0..D {
                grad_buf[fa * D + d] += w * ga[d];
            }
        }
    }

    if smoothness_weight > 0.0 {
        let twists = G::relative_twists(spline);
        if twists.len() >= 2 {
            let mut prev_jl = G::left_jacobian_inv(&twists[0])?;
            let mut prev_jr = G::right_jacobian_inv(&twists[0])?;
            for j in 0..(twists.len() - 1) {
                let curr_jl = G::left_jacobian_inv(&twists[j + 1])?;
                let curr_jr = G::right_jacobian_inv(&twists[j + 1])?;
                let diff = vec_sub(&twists[j + 1], &twists[j]);
                let blocks = [prev_jl, mat_neg_sum(&curr_jl, &prev_jr), curr_jr];
                for (a, block_a) in blocks.iter().enumerate() {
                    let ka = j + a;
                    if ka < free_start || ka >= free_end {
                        continue;
                    }
                    let fa = ka - free_start;
                    let ga = mat_transpose_mul_vec(block_a, &diff);
                    for d in 0..D {
                        grad_buf[fa * D + d] += smoothness_weight * ga[d];
                    }
                }
                prev_jl = curr_jl;
                prev_jr = curr_jr;
            }
        }
    }

    if !grad_buf.iter().all(|v| v.is_finite()) {
        return Err(LieError::NumericalOverflow);
    }
    Ok(inf_norm(grad_buf))
}

fn solve_banded(a: &mut [f64], rhs: &[f64], out: &mut [f64], band: usize) -> bool {
    let n = rhs.len();
    for i in 0..n {
        let start = i.saturating_sub(band);
        let mut value = rhs[i];
        for j in start..=i {
            let mut v = a[i * n + j];
            for k in start..j {
                v -= a[i * n + k] * a[j * n + k];
            }
            if i == j {
                if v <= 0. || !v.is_finite() {
                    return false;
                }
                a[i * n + i] = v.sqrt();
                out[i] = value / a[i * n + i];
            } else {
                let l = v / a[j * n + j];
                a[i * n + j] = l;
                value -= l * out[j];
            }
        }
    }
    for i in (0..n).rev() {
        let mut value = out[i];
        for j in i + 1..n.min(i + band + 1) {
            value -= a[j * n + i] * out[j];
        }
        out[i] = value / a[i * n + i];
    }
    out.iter().all(|v| v.is_finite())
}

#[derive(Default)]
pub(super) struct Scratch {
    matrices: Vec<f64>,
    vectors: Vec<f64>,
}
fn buffers(v: &mut Vec<f64>, size: usize, count: usize) -> Result<&mut [f64], LieError> {
    let len = size.checked_mul(count).ok_or(LieError::NumericalOverflow)?;
    v.try_reserve_exact(len.saturating_sub(v.len()))
        .map_err(|_| LieError::NumericalOverflow)?;
    v.resize(len, 0.);
    Ok(v)
}
#[allow(clippy::too_many_arguments)]
pub(super) fn fit_lsq_impl<G: FitGroup<D>, const D: usize>(
    degree: usize,
    knots: Vec<f64>,
    params: &[f64],
    target_poses: &[G],
    initial_ctrl: Option<&[G]>,
    sample_weights: Option<&[f64]>,
    options: FitOptions,
    scratch: &mut Scratch,
) -> Result<FitResult<G::Spline>, LieError> {
    let num_ctrl = validate_fit_inputs(
        degree,
        &knots,
        params,
        target_poses.len(),
        initial_ctrl.map(<[G]>::len),
        sample_weights,
        options,
    )?;

    let mut ctrl = match initial_ctrl {
        Some(init) => init.to_vec(),
        None => default_init_ctrl::<G, D>(degree, &knots, params, target_poses)?,
    };

    if initial_ctrl.is_none() {
        if options.pin_start == 1 {
            ctrl[0] = target_poses[0];
        }
        if options.pin_end == 1 {
            ctrl[num_ctrl - 1] = target_poses[target_poses.len() - 1];
        }
    }
    let knots_ref = knots.clone();
    let mut spline = G::new_spline(degree, knots, ctrl.clone())?;
    let mut trial_spline = spline.clone();
    let mut trial_ctrl = ctrl.clone();
    let mut diff_ws = DiffWorkspace::new(&knots_ref, degree)?;
    let mut spline_ws = SplineWorkspace::new(&knots_ref, degree)?;

    let free_start = options.pin_start;
    let free_end = num_ctrl - options.pin_end;
    let n_free = free_end - free_start;
    let n_vars = n_free.checked_mul(D).ok_or(LieError::NumericalOverflow)?;
    let h_len = n_vars
        .checked_mul(n_vars)
        .ok_or(LieError::NumericalOverflow)?;

    let (h_mat, h_damped) = buffers(&mut scratch.matrices, h_len, 2)?.split_at_mut(h_len);
    let (grad, rest) = buffers(&mut scratch.vectors, n_vars, 3)?.split_at_mut(n_vars);
    let (neg_grad, delta) = rest.split_at_mut(n_vars);
    let stride = degree + 1;
    let mut jac_pose = vec![[[0.0; D]; D]; stride];
    let mut jac_res = vec![[[0.0; D]; D]; stride];

    let (mut cost, mut max_residual_norm) = assemble_normal_equations::<G, D>(
        &spline,
        params,
        target_poses,
        sample_weights,
        free_start,
        free_end,
        options.smoothness_weight,
        &mut jac_pose,
        &mut jac_res,
        &mut diff_ws,
        h_mat,
        grad,
    )?;
    let initial_cost = cost;
    let mut grad_norm = inf_norm(grad);
    let mut converged = grad_norm <= options.grad_tol;
    let mut iterations = 0usize;
    let mut lambda = options.initial_damping;

    while !converged && iterations < options.max_iters {
        iterations += 1;
        for (dst, &g) in neg_grad.iter_mut().zip(grad.iter()) {
            *dst = -g;
        }

        let mut accepted = false;
        let mut stop_small_step = false;
        let mut stop_rel_cost = false;

        loop {
            h_damped.copy_from_slice(h_mat);
            for i in 0..n_vars {
                let diag = h_mat[i * n_vars + i];
                let scale = diag.max(1e-6);
                h_damped[i * n_vars + i] = diag + lambda * scale;
            }

            let solved = if n_vars <= 128 {
                let band = (degree.max(2) + 1) * D - 1;
                solve_banded(h_damped, neg_grad, delta, band)
            } else {
                solve_spd_dense(n_vars, h_damped, neg_grad, delta)?
            };
            if solved {
                let step_norm = l2_norm(delta);
                if step_norm <= options.step_tol && lambda > LOW_DAMPING_THRESHOLD {
                    break;
                }

                let mut retract_ok = true;
                for k in 0..n_free {
                    let mut d_k = [0.0; D];
                    d_k.copy_from_slice(&delta[k * D..(k + 1) * D]);
                    match G::rplus(&ctrl[free_start + k], &d_k) {
                        Ok(pose) => trial_ctrl[free_start + k] = pose,
                        Err(_) => {
                            retract_ok = false;
                            break;
                        }
                    }
                }

                if retract_ok && G::set_control_poses(&mut trial_spline, &trial_ctrl).is_ok() {
                    if let Ok((trial_cost, _trial_max_res)) = evaluate_cost::<G, D>(
                        &trial_spline,
                        params,
                        target_poses,
                        sample_weights,
                        options.smoothness_weight,
                        &mut spline_ws,
                    ) {
                        if trial_cost < cost {
                            let cost_drop = cost - trial_cost;
                            let prev_cost = cost;
                            let low_damping = lambda <= LOW_DAMPING_THRESHOLD;
                            ctrl[free_start..free_end]
                                .copy_from_slice(&trial_ctrl[free_start..free_end]);
                            std::mem::swap(&mut spline, &mut trial_spline);
                            if lambda > 0.0 {
                                lambda = (lambda / DAMPING_DOWN_FACTOR).max(MIN_DAMPING);
                            }
                            accepted = true;
                            if low_damping && step_norm <= options.step_tol {
                                stop_small_step = true;
                            }
                            if low_damping
                                && options.rel_cost_tol > 0.0
                                && cost_drop <= options.rel_cost_tol * prev_cost
                            {
                                stop_rel_cost = true;
                            }
                            break;
                        }
                        if trial_cost <= cost + ULP_FLOOR_MULTIPLIER * f64::EPSILON * cost.max(1.0)
                            && trial_cost <= initial_cost
                            && step_norm < ULP_FLOOR_STEP_BOUND
                        {
                            if let Ok(trial_grad_norm) = eval_grad_norm::<G, D>(
                                &trial_spline,
                                params,
                                target_poses,
                                sample_weights,
                                free_start,
                                free_end,
                                options.smoothness_weight,
                                &mut jac_pose,
                                &mut diff_ws,
                                neg_grad,
                            ) {
                                if trial_grad_norm < grad_norm {
                                    let low_damping = lambda <= LOW_DAMPING_THRESHOLD;
                                    ctrl[free_start..free_end]
                                        .copy_from_slice(&trial_ctrl[free_start..free_end]);
                                    std::mem::swap(&mut spline, &mut trial_spline);
                                    if lambda > 0.0 {
                                        lambda = (lambda / DAMPING_DOWN_FACTOR).max(MIN_DAMPING);
                                    }
                                    accepted = true;
                                    if low_damping && step_norm <= options.step_tol {
                                        stop_small_step = true;
                                    }
                                    if low_damping && options.rel_cost_tol > 0.0 {
                                        stop_rel_cost = true;
                                    }
                                    break;
                                }
                            }
                            for (dst, &g) in neg_grad.iter_mut().zip(grad.iter()) {
                                *dst = -g;
                            }
                        }
                    }
                }
            }

            if lambda == 0.0 {
                lambda = INITIAL_FALLBACK_DAMPING;
            } else if lambda >= MAX_DAMPING {
                break;
            } else {
                lambda = (lambda * DAMPING_UP_FACTOR).min(MAX_DAMPING);
            }
        }

        if accepted {
            let (new_cost, new_max_res) = assemble_normal_equations::<G, D>(
                &spline,
                params,
                target_poses,
                sample_weights,
                free_start,
                free_end,
                options.smoothness_weight,
                &mut jac_pose,
                &mut jac_res,
                &mut diff_ws,
                h_mat,
                grad,
            )?;
            cost = new_cost;
            max_residual_norm = new_max_res;
            grad_norm = inf_norm(grad);
            if grad_norm <= options.grad_tol || stop_small_step || stop_rel_cost {
                converged = true;
            }
        } else {
            break;
        }
    }

    Ok(FitResult {
        spline,
        iterations,
        initial_cost,
        final_cost: cost,
        max_residual_norm,
        grad_norm,
        converged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analytical_data_and_smoothness_gradient_matches_central_fd() {
        let degree = 3usize;
        let num_ctrl = 7usize;
        let so3_ctrl: Vec<SO3> = (0..num_ctrl)
            .map(|i| {
                let t = i as f64 * 0.25;
                SO3::exp(&[0.3 * t.sin(), -0.25 * t.cos(), 0.2 * t]).unwrap()
            })
            .collect();
        let se3_ctrl: Vec<SE3> = so3_ctrl
            .iter()
            .enumerate()
            .map(|(i, &r)| {
                let t = i as f64 * 0.3;
                SE3::from_rot_trans(r, [t, -0.4 * t, 0.2 * t * t]).unwrap()
            })
            .collect();

        let sp_so3 = SO3Spline::uniform_clamped(degree, so3_ctrl.clone()).unwrap();
        let sp_se3 = SE3Spline::uniform_clamped(degree, se3_ctrl.clone()).unwrap();
        let params = [0.0, 0.15, 0.33, 0.5, 0.72, 0.9, 1.0];
        let weights = [1.0, 0.5, 2.0, 1.5, 0.0, 0.8, 1.2];
        let so3_targets: Vec<SO3> = params
            .iter()
            .enumerate()
            .map(|(i, &u)| {
                sp_so3
                    .eval(u)
                    .unwrap()
                    .rplus(&[0.08 * (i as f64 + 1.0), -0.05, 0.04])
                    .unwrap()
            })
            .collect();
        let se3_targets: Vec<SE3> = params
            .iter()
            .enumerate()
            .map(|(i, &u)| {
                let s = 0.05 * (i as f64 + 1.0);
                sp_se3
                    .eval(u)
                    .unwrap()
                    .rplus(&[s, -0.5 * s, 0.3 * s, 0.04, -0.03, 0.05])
                    .unwrap()
            })
            .collect();

        let free_start = 1usize;
        let free_end = num_ctrl - 1;
        let n_free = free_end - free_start;
        let gamma = 0.75_f64;
        let h_step = 1e-6_f64;

        let mut ws_r = sp_so3.diff_workspace().unwrap();
        let mut sws_r = sp_so3.workspace().unwrap();
        let mut jp_r = vec![[[0.0; 3]; 3]; degree + 1];
        let mut jr_r = vec![[[0.0; 3]; 3]; degree + 1];
        let mut h_r = vec![0.0; (n_free * 3) * (n_free * 3)];
        let mut g_r = vec![0.0; n_free * 3];
        let _ = assemble_normal_equations::<SO3, 3>(
            &sp_so3,
            &params,
            &so3_targets,
            Some(&weights),
            free_start,
            free_end,
            gamma,
            &mut jp_r,
            &mut jr_r,
            &mut ws_r,
            &mut h_r,
            &mut g_r,
        )
        .unwrap();

        let mut max_so3_err = 0.0_f64;
        for f in 0..n_free {
            let k = free_start + f;
            for d in 0..3 {
                let mut e = [0.0; 3];
                e[d] = h_step;
                let mut cp = so3_ctrl.clone();
                cp[k] = so3_ctrl[k].rplus(&e).unwrap();
                e[d] = -h_step;
                let mut cm = so3_ctrl.clone();
                cm[k] = so3_ctrl[k].rplus(&e).unwrap();
                let sp_p = SO3Spline::new(degree, sp_so3.knots().to_vec(), cp).unwrap();
                let sp_m = SO3Spline::new(degree, sp_so3.knots().to_vec(), cm).unwrap();
                let (c_p, _) = evaluate_cost::<SO3, 3>(
                    &sp_p,
                    &params,
                    &so3_targets,
                    Some(&weights),
                    gamma,
                    &mut sws_r,
                )
                .unwrap();
                let (c_m, _) = evaluate_cost::<SO3, 3>(
                    &sp_m,
                    &params,
                    &so3_targets,
                    Some(&weights),
                    gamma,
                    &mut sws_r,
                )
                .unwrap();
                let fd = (c_p - c_m) / (2.0 * h_step);
                max_so3_err = max_so3_err.max((g_r[f * 3 + d] - fd).abs());
            }
        }
        assert!(max_so3_err <= 1e-8, "SO3 grad FD err={max_so3_err:.3e}");

        let mut ws_t = sp_se3.diff_workspace().unwrap();
        let mut sws_t = sp_se3.workspace().unwrap();
        let mut jp_t = vec![[[0.0; 6]; 6]; degree + 1];
        let mut jr_t = vec![[[0.0; 6]; 6]; degree + 1];
        let mut h_t = vec![0.0; (n_free * 6) * (n_free * 6)];
        let mut g_t = vec![0.0; n_free * 6];
        let _ = assemble_normal_equations::<SE3, 6>(
            &sp_se3,
            &params,
            &se3_targets,
            Some(&weights),
            free_start,
            free_end,
            gamma,
            &mut jp_t,
            &mut jr_t,
            &mut ws_t,
            &mut h_t,
            &mut g_t,
        )
        .unwrap();

        let mut max_se3_err = 0.0_f64;
        for f in 0..n_free {
            let k = free_start + f;
            for d in 0..6 {
                let mut e = [0.0; 6];
                e[d] = h_step;
                let mut cp = se3_ctrl.clone();
                cp[k] = se3_ctrl[k].rplus(&e).unwrap();
                e[d] = -h_step;
                let mut cm = se3_ctrl.clone();
                cm[k] = se3_ctrl[k].rplus(&e).unwrap();
                let sp_p = SE3Spline::new(degree, sp_se3.knots().to_vec(), cp).unwrap();
                let sp_m = SE3Spline::new(degree, sp_se3.knots().to_vec(), cm).unwrap();
                let (c_p, _) = evaluate_cost::<SE3, 6>(
                    &sp_p,
                    &params,
                    &se3_targets,
                    Some(&weights),
                    gamma,
                    &mut sws_t,
                )
                .unwrap();
                let (c_m, _) = evaluate_cost::<SE3, 6>(
                    &sp_m,
                    &params,
                    &se3_targets,
                    Some(&weights),
                    gamma,
                    &mut sws_t,
                )
                .unwrap();
                let fd = (c_p - c_m) / (2.0 * h_step);
                max_se3_err = max_se3_err.max((g_t[f * 6 + d] - fd).abs());
            }
        }
        assert!(max_se3_err <= 1e-8, "SE3 grad FD err={max_se3_err:.3e}");
    }
}
