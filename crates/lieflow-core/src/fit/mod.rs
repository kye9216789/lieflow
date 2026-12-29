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
        )
    }
}
