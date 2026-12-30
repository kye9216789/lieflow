mod solver;
mod split;

use crate::error::LieError;
use crate::lie::se3::SE3;
use crate::lie::so3::SO3;
use crate::spline::{SE3Spline, SO3Spline};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FitOptions {
    pub pin_start: usize,
    pub pin_end: usize,
    pub initial_damping: f64,
    pub smoothness_weight: f64,
    pub max_iters: usize,
    pub grad_tol: f64,
    pub step_tol: f64,
    pub rel_cost_tol: f64,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            pin_start: 0,
            pin_end: 0,
            initial_damping: 1e-6,
            smoothness_weight: 0.0,
            max_iters: 50,
            grad_tol: 1e-10,
            step_tol: 1e-12,
            rel_cost_tol: 1e-12,
        }
    }
}

#[derive(Debug, Clone)]
pub struct FitResult<S> {
    pub spline: S,
    pub iterations: usize,
    pub initial_cost: f64,
    pub final_cost: f64,
    pub max_residual_norm: f64,
    pub grad_norm: f64,
    pub converged: bool,
}

impl SO3Spline {
    pub fn fit_lsq(
        degree: usize,
        knots: Vec<f64>,
        params: &[f64],
        target_poses: &[SO3],
        initial_ctrl: Option<&[SO3]>,
        sample_weights: Option<&[f64]>,
        options: FitOptions,
    ) -> Result<FitResult<SO3Spline>, LieError> {
        solver::fit_lsq_impl::<SO3, 3>(
            degree,
            knots,
            params,
            target_poses,
            initial_ctrl,
            sample_weights,
            options,
            &mut solver::Scratch::default(),
        )
    }
}

impl SE3Spline {
    pub fn fit_lsq(
        degree: usize,
        knots: Vec<f64>,
        params: &[f64],
        target_poses: &[SE3],
        initial_ctrl: Option<&[SE3]>,
        sample_weights: Option<&[f64]>,
        options: FitOptions,
    ) -> Result<FitResult<SE3Spline>, LieError> {
        solver::fit_lsq_impl::<SE3, 6>(
            degree,
            knots,
            params,
            target_poses,
            initial_ctrl,
            sample_weights,
            options,
            &mut solver::Scratch::default(),
        )
    }
}

pub type BatchFitResult<S> = Vec<FitResult<S>>;

macro_rules! batch_fit {
    ($s:ty,$g:ty,$fit:path) => {
        impl $s {
            pub fn fit_lsq_batch(
                degree: usize,
                knots: &[f64],
                params: &[f64],
                targets: &[$g],
                initial: Option<&[$g]>,
                weights: Option<&[f64]>,
                options: FitOptions,
            ) -> Result<BatchFitResult<Self>, LieError> {
                let m = params.len();
                if m == 0 || targets.len() % m != 0 {
                    return Err(LieError::InvalidDomain);
                }
                let b = targets.len() / m;
                if b == 0 && initial.is_none() && (options.pin_start != 0 || options.pin_end != 0) {
                    return Err(LieError::InvalidDomain);
                }
                let n = knots.len().saturating_sub(degree).saturating_sub(1);
                let shared = weights.filter(|w| w.len() == m);
                solver::validate_fit_inputs(
                    degree,
                    knots,
                    params,
                    m,
                    initial.map(|_| n),
                    shared,
                    options,
                )?;
                if initial.is_some_and(|v| b.checked_mul(n) != Some(v.len()))
                    || weights.is_some_and(|v| v.len() != m && v.len() != targets.len())
                {
                    return Err(LieError::InvalidDomain);
                }
                let run = |scratch: &mut solver::Scratch, i: usize| {
                    $fit(
                        degree,
                        knots.to_vec(),
                        params,
                        &targets[i * m..(i + 1) * m],
                        initial.map(|v| &v[i * n..(i + 1) * n]),
                        shared.or_else(|| weights.map(|v| &v[i * m..(i + 1) * m])),
                        options,
                        scratch,
                    )
                };
                #[cfg(feature = "parallel")]
                {
                    use rayon::prelude::*;
                    (0..b)
                        .into_par_iter()
                        .map_init(solver::Scratch::default, run)
                        .collect()
                }
                #[cfg(not(feature = "parallel"))]
                {
                    let mut scratch = solver::Scratch::default();
                    (0..b).map(|i| run(&mut scratch, i)).collect()
                }
            }
        }
    };
}
batch_fit!(SO3Spline, SO3, solver::fit_lsq_impl::<SO3, 3>);
batch_fit!(SE3Spline, SE3, solver::fit_lsq_impl::<SE3, 6>);
batch_fit!(
    crate::SplitSE3Spline,
    SE3,
    crate::SplitSE3Spline::fit_with_scratch
);
