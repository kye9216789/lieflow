use crate::linalg::{solve_translation_lsq, DenseMatrix};
use crate::{FitOptions, FitResult, LieError, Side, SplitSE3Spline, SE3};
use rtgeomdl_basis::basis::find_span_side;

impl SplitSE3Spline {
    pub fn fit_lsq(
        degree: usize,
        knots: Vec<f64>,
        params: &[f64],
        targets: &[SE3],
        initial: Option<&[SE3]>,
        weights: Option<&[f64]>,
        options: FitOptions,
    ) -> Result<FitResult<Self>, LieError> {
        Self::fit_with_scratch(
            degree,
            knots,
            params,
            targets,
            initial,
            weights,
            options,
            &mut super::solver::Scratch::default(),
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn fit_with_scratch(
        degree: usize,
        knots: Vec<f64>,
        params: &[f64],
        targets: &[SE3],
        initial: Option<&[SE3]>,
        weights: Option<&[f64]>,
        options: FitOptions,
        scratch: &mut super::solver::Scratch,
    ) -> Result<FitResult<Self>, LieError> {
        let rotations = |poses: &[SE3]| poses.iter().map(SE3::rotation).collect::<Vec<_>>();
        let fit = super::solver::fit_lsq_impl::<crate::SO3, 3>(
            degree,
            knots,
            params,
            &rotations(targets),
            initial.map(rotations).as_deref(),
            weights,
            options,
            scratch,
        )?;
        let n = fit.spline.num_control_poses();
        let start = options.pin_start;
        let end = n - options.pin_end;
        let auto;
        let initial = if initial.is_none() && (start > 0 || end < n) {
            let mut controls = super::solver::default_init_ctrl::<SE3, 6>(
                degree,
                fit.spline.knots(),
                params,
                targets,
            )?;
            controls[0] = targets[0];
            controls[n - 1] = targets[targets.len() - 1];
            auto = controls;
            Some(auto.as_slice())
        } else {
            initial
        };
        let free = end - start;
        let smooth = if options.smoothness_weight > 0. {
            n.saturating_sub(2)
        } else {
            0
        };
        let m = params.len() + smooth;
        if options.max_iters != 0 && m < free {
            return Err(LieError::InvalidDomain);
        }
        let mut a = DenseMatrix::zeros(m, free);
        let mut b = DenseMatrix::zeros(m, 3);
        let knots = fit.spline.knots();
        let mut ws = fit.spline.workspace()?;
        for row in 0..m {
            let mut add = |col: usize, value: f64| {
                if (start..end).contains(&col) {
                    a[(row, col - start)] = value
                } else if let Some(ctrl) = initial {
                    for (axis, x) in ctrl[col].translation().into_iter().enumerate() {
                        b[(row, axis)] -= value * x
                    }
                }
            };
            if row < params.len() {
                let u = params[row];
                let w = weights.map_or(1., |x| x[row].sqrt());
                let span = find_span_side(n - 1, degree, u, knots, Side::Right)?;
                let cum = ws.eval_cumulative(span, u, 0)?;
                for i in 0..=degree {
                    add(
                        span - degree + i,
                        w * (cum[i] - cum.get(i + 1).copied().unwrap_or(0.)),
                    )
                }
                for (axis, x) in targets[row].translation().into_iter().enumerate() {
                    b[(row, axis)] += w * x
                }
            } else {
                for (i, c) in [1., -2., 1.].into_iter().enumerate() {
                    add(row - params.len() + i, c * options.smoothness_weight.sqrt())
                }
            }
        }
        let solution = if options.max_iters == 0 {
            DenseMatrix::from_fn(free, 3, |i, j| {
                initial.map_or(0., |v| v[start + i].translation()[j])
            })
        } else {
            solve_translation_lsq(&a, &b)?
        };
        let mut controls = Vec::with_capacity(n);
        for (i, &r) in fit.spline.control_poses().iter().enumerate() {
            if (start..end).contains(&i) {
                controls.push(SE3::from_rot_trans(
                    r,
                    std::array::from_fn(|j| solution[(i - start, j)]),
                )?)
            } else {
                controls.push(initial.ok_or(LieError::InvalidDomain)?[i])
            }
        }
        let mut initial_cost = fit.initial_cost;
        let mut final_cost = fit.final_cost;
        let spline = Self::new(degree, knots.to_owned(), controls)?;
        let mut workspace = spline.workspace()?;
        let mut max_residual_norm = 0.0_f64;
        let mut gradient = vec![[0.; 3]; free];
        for i in 0..m {
            let mut norm = 0.;
            for j in 0..3 {
                let mut before = -b[(i, j)];
                let mut after = before;
                for k in 0..free {
                    before += a[(i, k)] * initial.map_or(0., |v| v[start + k].translation()[j]);
                    after += a[(i, k)] * solution[(k, j)];
                }
                initial_cost += 0.5 * before * before;
                norm += after * after;
                for k in 0..free {
                    gradient[k][j] += a[(i, k)] * after;
                }
            }
            final_cost += 0.5 * norm;
            if i < params.len() {
                let pose = spline
                    .eval_jet_with_workspace(params[i], 0, Side::Right, &mut workspace)?
                    .pose;
                let angular = pose.rotation().rminus(&targets[i].rotation());
                let distance = pose
                    .translation()
                    .into_iter()
                    .zip(targets[i].translation())
                    .map(|(x, y)| x - y)
                    .chain(angular)
                    .fold(0.0_f64, f64::hypot);
                max_residual_norm = max_residual_norm.max(distance);
            }
        }
        if !initial_cost.is_finite() || !final_cost.is_finite() {
            return Err(LieError::NumericalOverflow);
        }
        if !gradient.iter().flatten().all(|v| v.is_finite()) || !max_residual_norm.is_finite() {
            return Err(LieError::NumericalOverflow);
        }
        let grad_norm = gradient
            .iter()
            .flatten()
            .fold(fit.grad_norm, |m, x| m.max(x.abs()));
        Ok(FitResult {
            spline,
            iterations: fit.iterations,
            initial_cost,
            final_cost,
            max_residual_norm,
            grad_norm,
            converged: fit.converged && (options.max_iters != 0 || grad_norm <= options.grad_tol),
        })
    }
}
