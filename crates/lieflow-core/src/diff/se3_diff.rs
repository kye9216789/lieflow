#[cfg(feature = "parallel")]
use rayon::prelude::*;
use rtgeomdl_basis::basis::{find_span_side, CsrMatrix, Side};
use rtgeomdl_basis::BasisError;

use crate::diff::la::{
    map_internal_err, mat_add_assign, mat_all_finite, mat_mul, mat_mul_vec, mat_scale,
    mat_sub_assign, mat_transpose_mul_vec, vec_add, vec_add_assign, vec_all_finite, vec_axpy,
    vec_dot, vec_scale, vec_sub, vec_sub_assign,
};
use crate::diff::workspace::{DiffWorkspace, SE3StepJacs, SE3StepTape};
use crate::diff::{SE3JetCotangent, SE3JetTangent};
use crate::error::LieError;
use crate::lie::se3::SE3;
#[cfg(feature = "parallel")]
use crate::spline::cumulative::PARALLEL_BATCH_THRESHOLD;
use crate::spline::cumulative::{
    eval_cumulative_stack, validate_order, validate_param_in_domain, MAX_CUM_DERIV_ORDER,
    STACK_DEGREE_LIMIT,
};
use crate::spline::{SE3Jet, SE3Spline};

const BATCH_STACK_LIMIT: usize = 256;

#[inline]
fn cotangent_all_finite(c: &SE3JetCotangent) -> bool {
    vec_all_finite(&c.pose)
        && vec_all_finite(&c.vel)
        && vec_all_finite(&c.acc)
        && vec_all_finite(&c.jerk)
}

#[inline]
fn jet_all_finite(jet: &SE3Jet, max_order: usize) -> bool {
    vec_all_finite(&jet.pose.translation())
        && jet
            .pose
            .rotation()
            .quaternion()
            .iter()
            .all(|x| x.is_finite())
        && (max_order < 1 || vec_all_finite(&jet.vel))
        && (max_order < 2 || vec_all_finite(&jet.acc))
        && (max_order < 3 || vec_all_finite(&jet.jerk))
}

#[inline]
fn tangent_all_finite(tan: &SE3JetTangent, max_order: usize) -> bool {
    vec_all_finite(&tan.pose)
        && (max_order < 1 || vec_all_finite(&tan.vel))
        && (max_order < 2 || vec_all_finite(&tan.acc))
        && (max_order < 3 || vec_all_finite(&tan.jerk))
}

#[allow(clippy::too_many_arguments)]
fn se3_forward_tape(
    control_poses: &[SE3],
    relative_twists: &[[f64; 6]],
    degree: usize,
    span: usize,
    max_order: usize,
    cum: &[f64],
    tape: &mut [SE3StepTape],
    step_jacs: Option<&mut [SE3StepJacs]>,
) -> Result<SE3Jet, LieError> {
    let p = degree;
    let stride = p + 1;
    let base = span - p;
    let mut pose = control_poses[base];
    let mut xi = [0.0; 6];
    let mut dxi = [0.0; 6];
    let mut ddxi = [0.0; 6];
    let mut jacs_opt = step_jacs;

    for j in 1..=p {
        let omega = relative_twists[base + j - 1];
        let l0 = cum[j];
        let scaled = vec_scale(l0, &omega);
        let a_j = SE3::exp(&scaled).map_err(map_internal_err)?;
        pose = pose.compose(&a_j);

        let mut a_vec = [0.0; 6];
        let mut b_vec = [0.0; 6];
        let mut da_vec = [0.0; 6];
        let mut c_vec = [0.0; 6];

        if max_order >= 1 {
            let l1 = cum[stride + j];
            a_vec = a_j.adjoint_inv_apply(&xi);
            let next_xi = vec_add(&a_vec, &vec_scale(l1, &omega));

            if max_order >= 2 {
                let l2 = cum[2 * stride + j];
                b_vec = a_j.adjoint_inv_apply(&dxi);
                let ad_w_a = SE3::lie_bracket(&omega, &a_vec);
                da_vec = vec_sub(&b_vec, &vec_scale(l1, &ad_w_a));
                let next_dxi = vec_add(&da_vec, &vec_scale(l2, &omega));

                if max_order >= 3 {
                    let l3 = cum[3 * stride + j];
                    c_vec = a_j.adjoint_inv_apply(&ddxi);
                    let s_vec = vec_add(&b_vec, &da_vec);
                    let ad_w_s = SE3::lie_bracket(&omega, &s_vec);
                    let dda_vec = vec_sub(
                        &vec_sub(&c_vec, &vec_scale(l1, &ad_w_s)),
                        &vec_scale(l2, &ad_w_a),
                    );
                    ddxi = vec_add(&dda_vec, &vec_scale(l3, &omega));
                }
                dxi = next_dxi;
            }
            xi = next_xi;
        }

        tape[j - 1] = SE3StepTape {
            a_pose: a_j,
            a_vec,
            b_vec,
            da_vec,
            c_vec,
        };

        if let Some(jacs) = jacs_opt.as_deref_mut() {
            jacs[j - 1] = SE3StepJacs {
                jr_scaled: SE3::right_jacobian(&scaled).map_err(map_internal_err)?,
                jr_inv: SE3::right_jacobian_inv(&omega).map_err(map_internal_err)?,
                jl_inv: SE3::left_jacobian_inv(&omega).map_err(map_internal_err)?,
            };
        }
    }

    let jet = SE3Jet {
        pose,
        vel: xi,
        acc: dxi,
        jerk: ddxi,
    };
    if !jet_all_finite(&jet, max_order) {
        return Err(LieError::Basis(BasisError::NumericalOverflow));
    }
    Ok(jet)
}

#[allow(clippy::too_many_arguments)]
fn se3_reverse_sweep(
    relative_twists: &[[f64; 6]],
    degree: usize,
    span: usize,
    max_order: usize,
    cum: &[f64],
    tape: &[SE3StepTape],
    step_jacs: &[SE3StepJacs],
    cotangent: &SE3JetCotangent,
    bar_eta: &mut [[f64; 6]],
) -> Result<f64, LieError> {
    let p = degree;
    let stride = p + 1;
    let base = span - p;

    bar_eta[..stride].fill([0.0; 6]);
    let mut bar_p = cotangent.pose;
    let mut bar_xi = if max_order >= 1 {
        cotangent.vel
    } else {
        [0.0; 6]
    };
    let mut bar_dxi = if max_order >= 2 {
        cotangent.acc
    } else {
        [0.0; 6]
    };
    let mut bar_ddxi = if max_order >= 3 {
        cotangent.jerk
    } else {
        [0.0; 6]
    };
    let mut bar_u = 0.0;

    for j in (1..=p).rev() {
        let omega = relative_twists[base + j - 1];
        let step = &tape[j - 1];
        let jacs = &step_jacs[j - 1];
        let l0 = cum[j];
        let l1 = cum[stride + j];

        let mut bar_alpha = [0.0; 6];
        let mut bar_omega = [0.0; 6];
        let mut bar_a = [0.0; 6];
        let mut bar_b = [0.0; 6];
        let mut bar_da = [0.0; 6];

        if max_order >= 3 {
            let l2 = cum[2 * stride + j];
            let l3 = cum[3 * stride + j];
            let l4 = cum[4 * stride + j];
            let g = bar_ddxi;

            vec_axpy(&mut bar_omega, l3, &g);
            bar_u += l4 * vec_dot(&omega, &g);

            let s_vec = vec_add(&step.b_vec, &step.da_vec);
            let ad_w_s = SE3::lie_bracket(&omega, &s_vec);
            let ad_w_a = SE3::lie_bracket(&omega, &step.a_vec);
            bar_u -= l2 * vec_dot(&ad_w_s, &g);
            bar_u -= l3 * vec_dot(&ad_w_a, &g);

            vec_axpy(&mut bar_omega, l1, &SE3::lie_bracket_transpose(&s_vec, &g));
            vec_axpy(
                &mut bar_omega,
                l2,
                &SE3::lie_bracket_transpose(&step.a_vec, &g),
            );

            let ad_t_w_g = SE3::lie_bracket_transpose(&omega, &g);
            vec_axpy(&mut bar_b, -l1, &ad_t_w_g);
            vec_axpy(&mut bar_da, -l1, &ad_t_w_g);
            vec_axpy(&mut bar_a, -l2, &ad_t_w_g);

            vec_add_assign(&mut bar_alpha, &SE3::lie_bracket_transpose(&step.c_vec, &g));
            bar_ddxi = step.a_pose.adjoint_inv_transpose_apply(&g);
        }

        if max_order >= 2 {
            let l2 = cum[2 * stride + j];
            let l3 = cum[3 * stride + j];
            let g = bar_dxi;

            vec_add_assign(&mut bar_da, &g);
            vec_axpy(&mut bar_omega, l2, &g);
            bar_u += l3 * vec_dot(&omega, &g);

            let h = bar_da;
            vec_add_assign(&mut bar_b, &h);
            let ad_w_a = SE3::lie_bracket(&omega, &step.a_vec);
            bar_u -= l2 * vec_dot(&ad_w_a, &h);
            vec_axpy(
                &mut bar_omega,
                l1,
                &SE3::lie_bracket_transpose(&step.a_vec, &h),
            );
            vec_axpy(&mut bar_a, -l1, &SE3::lie_bracket_transpose(&omega, &h));

            vec_add_assign(
                &mut bar_alpha,
                &SE3::lie_bracket_transpose(&step.b_vec, &bar_b),
            );
            bar_dxi = step.a_pose.adjoint_inv_transpose_apply(&bar_b);
        }

        if max_order >= 1 {
            let l2 = cum[2 * stride + j];
            let g = bar_xi;

            vec_add_assign(&mut bar_a, &g);
            vec_axpy(&mut bar_omega, l1, &g);
            bar_u += l2 * vec_dot(&omega, &g);

            vec_add_assign(
                &mut bar_alpha,
                &SE3::lie_bracket_transpose(&step.a_vec, &bar_a),
            );
            bar_xi = step.a_pose.adjoint_inv_transpose_apply(&bar_a);
        }

        vec_add_assign(&mut bar_alpha, &bar_p);
        bar_p = step.a_pose.adjoint_inv_transpose_apply(&bar_p);

        vec_axpy(
            &mut bar_omega,
            l0,
            &mat_transpose_mul_vec(&jacs.jr_scaled, &bar_alpha),
        );
        bar_u += l1 * vec_dot(&omega, &bar_alpha);

        vec_add_assign(
            &mut bar_eta[j],
            &mat_transpose_mul_vec(&jacs.jr_inv, &bar_omega),
        );
        vec_sub_assign(
            &mut bar_eta[j - 1],
            &mat_transpose_mul_vec(&jacs.jl_inv, &bar_omega),
        );
    }

    vec_add_assign(&mut bar_eta[0], &bar_p);

    if !bar_u.is_finite() || !bar_eta[..stride].iter().all(vec_all_finite) {
        return Err(LieError::Basis(BasisError::NumericalOverflow));
    }
    Ok(bar_u)
}

impl SE3Spline {
    pub fn diff_workspace(&self) -> Result<DiffWorkspace<'_>, LieError> {
        DiffWorkspace::new(self.knots(), self.degree())
    }

    fn eval_jvp_from_cum(
        &self,
        span: usize,
        max_order: usize,
        cum: &[f64],
        d_ctrl: &[[f64; 6]],
        d_u: f64,
    ) -> Result<(SE3Jet, SE3JetTangent), LieError> {
        let p = self.degree();
        let stride = p + 1;
        let base = span - p;
        let poses = self.control_poses();
        let twists = self.relative_twists();

        let mut pose = poses[base];
        let mut xi = [0.0; 6];
        let mut dxi = [0.0; 6];
        let mut ddxi = [0.0; 6];

        let mut d_p = d_ctrl[base];
        let mut d_xi = [0.0; 6];
        let mut d_dxi = [0.0; 6];
        let mut d_ddxi = [0.0; 6];

        for j in 1..=p {
            let omega = twists[base + j - 1];
            let l0 = cum[j];
            let l1 = cum[stride + j];
            let scaled = vec_scale(l0, &omega);
            let a_j = SE3::exp(&scaled).map_err(map_internal_err)?;
            pose = pose.compose(&a_j);

            let jr_inv = SE3::right_jacobian_inv(&omega).map_err(map_internal_err)?;
            let jl_inv = SE3::left_jacobian_inv(&omega).map_err(map_internal_err)?;
            let d_omega = vec_sub(
                &mat_mul_vec(&jr_inv, &d_ctrl[base + j]),
                &mat_mul_vec(&jl_inv, &d_ctrl[base + j - 1]),
            );
            let jr_scaled = SE3::right_jacobian(&scaled).map_err(map_internal_err)?;
            let d_alpha = vec_add(
                &vec_scale(l0, &mat_mul_vec(&jr_scaled, &d_omega)),
                &vec_scale(l1 * d_u, &omega),
            );
            d_p = vec_add(&a_j.adjoint_inv_apply(&d_p), &d_alpha);

            if max_order >= 1 {
                let l2 = cum[2 * stride + j];
                let a_vec = a_j.adjoint_inv_apply(&xi);
                let next_xi = vec_add(&a_vec, &vec_scale(l1, &omega));
                let d_a = vec_add(
                    &a_j.adjoint_inv_apply(&d_xi),
                    &SE3::lie_bracket(&a_vec, &d_alpha),
                );
                let next_d_xi = vec_add(
                    &d_a,
                    &vec_add(&vec_scale(l1, &d_omega), &vec_scale(l2 * d_u, &omega)),
                );

                if max_order >= 2 {
                    let l3 = cum[3 * stride + j];
                    let b_vec = a_j.adjoint_inv_apply(&dxi);
                    let ad_w_a = SE3::lie_bracket(&omega, &a_vec);
                    let da_vec = vec_sub(&b_vec, &vec_scale(l1, &ad_w_a));
                    let next_dxi = vec_add(&da_vec, &vec_scale(l2, &omega));

                    let d_b = vec_add(
                        &a_j.adjoint_inv_apply(&d_dxi),
                        &SE3::lie_bracket(&b_vec, &d_alpha),
                    );
                    let ad_dw_a = SE3::lie_bracket(&d_omega, &a_vec);
                    let ad_w_da = SE3::lie_bracket(&omega, &d_a);
                    let d_da = vec_sub(
                        &d_b,
                        &vec_add(
                            &vec_scale(l2 * d_u, &ad_w_a),
                            &vec_scale(l1, &vec_add(&ad_dw_a, &ad_w_da)),
                        ),
                    );
                    let next_d_dxi = vec_add(
                        &d_da,
                        &vec_add(&vec_scale(l2, &d_omega), &vec_scale(l3 * d_u, &omega)),
                    );

                    if max_order >= 3 {
                        let l4 = cum[4 * stride + j];
                        let c_vec = a_j.adjoint_inv_apply(&ddxi);
                        let s_vec = vec_add(&b_vec, &da_vec);
                        let ad_w_s = SE3::lie_bracket(&omega, &s_vec);
                        let dda_vec = vec_sub(
                            &vec_sub(&c_vec, &vec_scale(l1, &ad_w_s)),
                            &vec_scale(l2, &ad_w_a),
                        );
                        ddxi = vec_add(&dda_vec, &vec_scale(l3, &omega));

                        let d_c = vec_add(
                            &a_j.adjoint_inv_apply(&d_ddxi),
                            &SE3::lie_bracket(&c_vec, &d_alpha),
                        );
                        let d_s = vec_add(&d_b, &d_da);
                        let ad_dw_s = SE3::lie_bracket(&d_omega, &s_vec);
                        let ad_w_ds = SE3::lie_bracket(&omega, &d_s);
                        let term_s = vec_add(
                            &vec_scale(l2 * d_u, &ad_w_s),
                            &vec_scale(l1, &vec_add(&ad_dw_s, &ad_w_ds)),
                        );
                        let term_a = vec_add(
                            &vec_scale(l3 * d_u, &ad_w_a),
                            &vec_scale(l2, &vec_add(&ad_dw_a, &ad_w_da)),
                        );
                        let d_dda = vec_sub(&vec_sub(&d_c, &term_s), &term_a);
                        d_ddxi = vec_add(
                            &d_dda,
                            &vec_add(&vec_scale(l3, &d_omega), &vec_scale(l4 * d_u, &omega)),
                        );
                    }
                    dxi = next_dxi;
                    d_dxi = next_d_dxi;
                }
                xi = next_xi;
                d_xi = next_d_xi;
            }
        }

        let jet = SE3Jet {
            pose,
            vel: xi,
            acc: dxi,
            jerk: ddxi,
        };
        let tan = SE3JetTangent {
            pose: d_p,
            vel: d_xi,
            acc: d_dxi,
            jerk: d_ddxi,
        };
        if !jet_all_finite(&jet, max_order) || !tangent_all_finite(&tan, max_order) {
            return Err(LieError::Basis(BasisError::NumericalOverflow));
        }
        Ok((jet, tan))
    }

    pub fn jvp_jet_with_workspace(
        &self,
        u: f64,
        max_order: usize,
        side: Side,
        d_ctrl: &[[f64; 6]],
        d_u: f64,
        ws: &mut DiffWorkspace<'_>,
    ) -> Result<(SE3Jet, SE3JetTangent), LieError> {
        validate_order(max_order)?;
        validate_param_in_domain(u, self.domain())?;
        if d_ctrl.len() != self.num_control_poses() {
            return Err(LieError::DimensionMismatch {
                expected: self.num_control_poses(),
                actual: d_ctrl.len(),
            });
        }
        if !d_u.is_finite() || !d_ctrl.iter().all(vec_all_finite) {
            return Err(LieError::NonFiniteInput);
        }
        if !ws.matches(self.degree(), self.knots()) {
            return Err(LieError::InvalidKnotVector);
        }
        let n = self.num_control_poses() - 1;
        let span = find_span_side(n, self.degree(), u, self.knots(), side)?;
        let cum_order = max_order + 1;
        ws.prepare_cum(span, u, cum_order)?;
        let cum = ws.spline_ws.cum_slice(cum_order);
        self.eval_jvp_from_cum(span, max_order, cum, d_ctrl, d_u)
    }

    pub fn jvp_jet(
        &self,
        u: f64,
        max_order: usize,
        d_ctrl: &[[f64; 6]],
        d_u: f64,
    ) -> Result<(SE3Jet, SE3JetTangent), LieError> {
        validate_order(max_order)?;
        validate_param_in_domain(u, self.domain())?;
        if d_ctrl.len() != self.num_control_poses() {
            return Err(LieError::DimensionMismatch {
                expected: self.num_control_poses(),
                actual: d_ctrl.len(),
            });
        }
        if !d_u.is_finite() || !d_ctrl.iter().all(vec_all_finite) {
            return Err(LieError::NonFiniteInput);
        }
        if self.degree() <= STACK_DEGREE_LIMIT {
            let n = self.num_control_poses() - 1;
            let span = find_span_side(n, self.degree(), u, self.knots(), Side::Right)?;
            let cum_order = max_order + 1;
            let mut cum = [0.0; (MAX_CUM_DERIV_ORDER + 1) * (STACK_DEGREE_LIMIT + 1)];
            eval_cumulative_stack(span, u, self.degree(), cum_order, self.knots(), &mut cum)?;
            let required = (cum_order + 1) * (self.degree() + 1);
            self.eval_jvp_from_cum(span, max_order, &cum[..required], d_ctrl, d_u)
        } else {
            let mut ws = self.diff_workspace()?;
            self.jvp_jet_with_workspace(u, max_order, Side::Right, d_ctrl, d_u, &mut ws)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vjp_jet_active_with_workspace_into(
        &self,
        u: f64,
        max_order: usize,
        side: Side,
        cotangent: &SE3JetCotangent,
        bar_ctrl_active: &mut [[f64; 6]],
        ws: &mut DiffWorkspace<'_>,
    ) -> Result<(SE3Jet, usize, f64), LieError> {
        validate_order(max_order)?;
        validate_param_in_domain(u, self.domain())?;
        let stride = self.degree() + 1;
        if bar_ctrl_active.len() < stride {
            return Err(LieError::OutputBufferTooSmall {
                required: stride,
                actual: bar_ctrl_active.len(),
            });
        }
        if !cotangent_all_finite(cotangent) {
            return Err(LieError::NonFiniteInput);
        }
        if !ws.matches(self.degree(), self.knots()) {
            return Err(LieError::InvalidKnotVector);
        }
        let n = self.num_control_poses() - 1;
        let span = find_span_side(n, self.degree(), u, self.knots(), side)?;
        let cum_order = max_order + 1;
        ws.prepare_cum(span, u, cum_order)?;
        let cum = ws.spline_ws.cum_slice(cum_order);
        let jet = se3_forward_tape(
            self.control_poses(),
            self.relative_twists(),
            self.degree(),
            span,
            max_order,
            cum,
            &mut ws.se3_tape,
            Some(&mut ws.se3_jacs),
        )?;
        let bar_u = se3_reverse_sweep(
            self.relative_twists(),
            self.degree(),
            span,
            max_order,
            cum,
            &ws.se3_tape,
            &ws.se3_jacs,
            cotangent,
            &mut ws.bar_eta_se3,
        )?;
        bar_ctrl_active[..stride].copy_from_slice(&ws.bar_eta_se3[..stride]);
        Ok((jet, span - self.degree(), bar_u))
    }

    pub fn vjp_jet(
        &self,
        u: f64,
        max_order: usize,
        cotangent: &SE3JetCotangent,
    ) -> Result<(SE3Jet, Vec<[f64; 6]>, f64), LieError> {
        let mut ws = self.diff_workspace()?;
        let stride = self.degree() + 1;
        let mut active = vec![[0.0; 6]; stride];
        let (jet, first, bar_u) = self.vjp_jet_active_with_workspace_into(
            u,
            max_order,
            Side::Right,
            cotangent,
            &mut active,
            &mut ws,
        )?;
        let mut full = vec![[0.0; 6]; self.num_control_poses()];
        full[first..first + stride].copy_from_slice(&active);
        Ok((jet, full, bar_u))
    }

    pub fn vjp_jets_batch_with_workspace_into(
        &self,
        params: &[f64],
        max_order: usize,
        cotangents: &[SE3JetCotangent],
        bar_ctrl_out: &mut [[f64; 6]],
        bar_params_out: &mut [f64],
        ws: &mut DiffWorkspace<'_>,
    ) -> Result<(), LieError> {
        validate_order(max_order)?;
        let m = params.len();
        let num_ctrl = self.num_control_poses();
        if cotangents.len() != m {
            return Err(LieError::DimensionMismatch {
                expected: m,
                actual: cotangents.len(),
            });
        }
        if bar_ctrl_out.len() < num_ctrl {
            return Err(LieError::OutputBufferTooSmall {
                required: num_ctrl,
                actual: bar_ctrl_out.len(),
            });
        }
        if bar_params_out.len() < m {
            return Err(LieError::OutputBufferTooSmall {
                required: m,
                actual: bar_params_out.len(),
            });
        }
        if !ws.matches(self.degree(), self.knots()) {
            return Err(LieError::InvalidKnotVector);
        }
        for &u in params {
            validate_param_in_domain(u, self.domain())?;
        }
        for c in cotangents {
            if !cotangent_all_finite(c) {
                return Err(LieError::NonFiniteInput);
            }
        }
        if m == 0 {
            bar_ctrl_out[..num_ctrl].fill([0.0; 6]);
            return Ok(());
        }

        let p = self.degree();
        let stride = p + 1;
        let n = num_ctrl - 1;
        let cum_order = max_order + 1;
        ws.batch_bar_se3[..num_ctrl].fill([0.0; 6]);

        if m <= BATCH_STACK_LIMIT {
            let mut bar_params_buf = [0.0; BATCH_STACK_LIMIT];
            for (idx, (&u, cot)) in params.iter().zip(cotangents.iter()).enumerate() {
                let span = find_span_side(n, p, u, self.knots(), Side::Right)?;
                ws.prepare_cum(span, u, cum_order)?;
                let cum = ws.spline_ws.cum_slice(cum_order);
                let _ = se3_forward_tape(
                    self.control_poses(),
                    self.relative_twists(),
                    p,
                    span,
                    max_order,
                    cum,
                    &mut ws.se3_tape,
                    Some(&mut ws.se3_jacs),
                )?;
                let bar_u = se3_reverse_sweep(
                    self.relative_twists(),
                    p,
                    span,
                    max_order,
                    cum,
                    &ws.se3_tape,
                    &ws.se3_jacs,
                    cot,
                    &mut ws.bar_eta_se3,
                )?;
                bar_params_buf[idx] = bar_u;
                let first = span - p;
                for k in 0..stride {
                    vec_add_assign(&mut ws.batch_bar_se3[first + k], &ws.bar_eta_se3[k]);
                }
            }
            if !ws.batch_bar_se3[..num_ctrl].iter().all(vec_all_finite) {
                return Err(LieError::Basis(BasisError::NumericalOverflow));
            }
            bar_ctrl_out[..num_ctrl].copy_from_slice(&ws.batch_bar_se3[..num_ctrl]);
            bar_params_out[..m].copy_from_slice(&bar_params_buf[..m]);
            return Ok(());
        }

        for (&u, cot) in params.iter().zip(cotangents.iter()) {
            let span = find_span_side(n, p, u, self.knots(), Side::Right)?;
            ws.prepare_cum(span, u, cum_order)?;
            let cum = ws.spline_ws.cum_slice(cum_order);
            let _ = se3_forward_tape(
                self.control_poses(),
                self.relative_twists(),
                p,
                span,
                max_order,
                cum,
                &mut ws.se3_tape,
                Some(&mut ws.se3_jacs),
            )?;
            let _ = se3_reverse_sweep(
                self.relative_twists(),
                p,
                span,
                max_order,
                cum,
                &ws.se3_tape,
                &ws.se3_jacs,
                cot,
                &mut ws.bar_eta_se3,
            )?;
            let first = span - p;
            for k in 0..stride {
                vec_add_assign(&mut ws.batch_bar_se3[first + k], &ws.bar_eta_se3[k]);
                if !vec_all_finite(&ws.batch_bar_se3[first + k]) {
                    return Err(LieError::Basis(BasisError::NumericalOverflow));
                }
            }
        }
        if !ws.batch_bar_se3[..num_ctrl].iter().all(vec_all_finite) {
            return Err(LieError::Basis(BasisError::NumericalOverflow));
        }

        bar_ctrl_out[..num_ctrl].copy_from_slice(&ws.batch_bar_se3[..num_ctrl]);
        for (dst, (&u, cot)) in bar_params_out[..m]
            .iter_mut()
            .zip(params.iter().zip(cotangents.iter()))
        {
            let span = find_span_side(n, p, u, self.knots(), Side::Right)?;
            ws.prepare_cum(span, u, cum_order)?;
            let cum = ws.spline_ws.cum_slice(cum_order);
            let _ = se3_forward_tape(
                self.control_poses(),
                self.relative_twists(),
                p,
                span,
                max_order,
                cum,
                &mut ws.se3_tape,
                Some(&mut ws.se3_jacs),
            )?;
            *dst = se3_reverse_sweep(
                self.relative_twists(),
                p,
                span,
                max_order,
                cum,
                &ws.se3_tape,
                &ws.se3_jacs,
                cot,
                &mut ws.bar_eta_se3,
            )?;
        }
        Ok(())
    }

    pub fn vjp_jets_batch_into(
        &self,
        params: &[f64],
        max_order: usize,
        cotangents: &[SE3JetCotangent],
        bar_ctrl_out: &mut [[f64; 6]],
        bar_params_out: &mut [f64],
    ) -> Result<(), LieError> {
        validate_order(max_order)?;
        let m = params.len();
        let num_ctrl = self.num_control_poses();
        if cotangents.len() != m {
            return Err(LieError::DimensionMismatch {
                expected: m,
                actual: cotangents.len(),
            });
        }
        if bar_ctrl_out.len() < num_ctrl {
            return Err(LieError::OutputBufferTooSmall {
                required: num_ctrl,
                actual: bar_ctrl_out.len(),
            });
        }
        if bar_params_out.len() < m {
            return Err(LieError::OutputBufferTooSmall {
                required: m,
                actual: bar_params_out.len(),
            });
        }
        for &u in params {
            validate_param_in_domain(u, self.domain())?;
        }
        for c in cotangents {
            if !cotangent_all_finite(c) {
                return Err(LieError::NonFiniteInput);
            }
        }
        if m == 0 {
            bar_ctrl_out[..num_ctrl].fill([0.0; 6]);
            return Ok(());
        }

        #[cfg(feature = "parallel")]
        if m >= PARALLEL_BATCH_THRESHOLD {
            let p = self.degree();
            let stride = p + 1;
            let n = num_ctrl - 1;
            let cum_order = max_order + 1;
            let active_total =
                m.checked_mul(stride)
                    .ok_or(LieError::Basis(BasisError::InvalidRange {
                        reason: "batch active VJP buffer size overflows usize",
                    }))?;
            let mut firsts = vec![0usize; m];
            let mut bar_actives = vec![[0.0; 6]; active_total];
            let mut bar_params_tmp = vec![0.0; m];
            let chunk_size = 64usize;

            params
                .par_chunks(chunk_size)
                .zip(cotangents.par_chunks(chunk_size))
                .zip(firsts.par_chunks_mut(chunk_size))
                .zip(bar_actives.par_chunks_mut(chunk_size * stride))
                .zip(bar_params_tmp.par_chunks_mut(chunk_size))
                .try_for_each_init(
                    || self.diff_workspace(),
                    |ws_res, ((((p_ch, c_ch), f_ch), a_ch), bp_ch)| {
                        let ws = match ws_res {
                            Ok(ws) => ws,
                            Err(err) => return Err(*err),
                        };
                        for (i, (&u, cot)) in p_ch.iter().zip(c_ch.iter()).enumerate() {
                            let span = find_span_side(n, p, u, self.knots(), Side::Right)?;
                            ws.prepare_cum(span, u, cum_order)?;
                            let cum = ws.spline_ws.cum_slice(cum_order);
                            let _ = se3_forward_tape(
                                self.control_poses(),
                                self.relative_twists(),
                                p,
                                span,
                                max_order,
                                cum,
                                &mut ws.se3_tape,
                                Some(&mut ws.se3_jacs),
                            )?;
                            let bar_u = se3_reverse_sweep(
                                self.relative_twists(),
                                p,
                                span,
                                max_order,
                                cum,
                                &ws.se3_tape,
                                &ws.se3_jacs,
                                cot,
                                &mut ws.bar_eta_se3,
                            )?;
                            f_ch[i] = span - p;
                            bp_ch[i] = bar_u;
                            a_ch[i * stride..(i + 1) * stride]
                                .copy_from_slice(&ws.bar_eta_se3[..stride]);
                        }
                        Ok(())
                    },
                )?;

            let mut bar_ctrl_tmp = vec![[0.0; 6]; num_ctrl];
            for (idx, &first) in firsts.iter().enumerate() {
                let slice = &bar_actives[idx * stride..(idx + 1) * stride];
                for k in 0..stride {
                    vec_add_assign(&mut bar_ctrl_tmp[first + k], &slice[k]);
                }
            }
            if !bar_ctrl_tmp.iter().all(vec_all_finite) {
                return Err(LieError::Basis(BasisError::NumericalOverflow));
            }
            bar_ctrl_out[..num_ctrl].copy_from_slice(&bar_ctrl_tmp);
            bar_params_out[..m].copy_from_slice(&bar_params_tmp);
            return Ok(());
        }

        let mut ws = self.diff_workspace()?;
        let mut bar_params_tmp = vec![0.0; m];
        let p = self.degree();
        let stride = p + 1;
        let n = num_ctrl - 1;
        let cum_order = max_order + 1;
        ws.batch_bar_se3[..num_ctrl].fill([0.0; 6]);
        for (idx, (&u, cot)) in params.iter().zip(cotangents.iter()).enumerate() {
            let span = find_span_side(n, p, u, self.knots(), Side::Right)?;
            ws.prepare_cum(span, u, cum_order)?;
            let cum = ws.spline_ws.cum_slice(cum_order);
            let _ = se3_forward_tape(
                self.control_poses(),
                self.relative_twists(),
                p,
                span,
                max_order,
                cum,
                &mut ws.se3_tape,
                Some(&mut ws.se3_jacs),
            )?;
            let bar_u = se3_reverse_sweep(
                self.relative_twists(),
                p,
                span,
                max_order,
                cum,
                &ws.se3_tape,
                &ws.se3_jacs,
                cot,
                &mut ws.bar_eta_se3,
            )?;
            bar_params_tmp[idx] = bar_u;
            let first = span - p;
            for k in 0..stride {
                vec_add_assign(&mut ws.batch_bar_se3[first + k], &ws.bar_eta_se3[k]);
            }
        }
        if !ws.batch_bar_se3[..num_ctrl].iter().all(vec_all_finite) {
            return Err(LieError::Basis(BasisError::NumericalOverflow));
        }
        bar_ctrl_out[..num_ctrl].copy_from_slice(&ws.batch_bar_se3[..num_ctrl]);
        bar_params_out[..m].copy_from_slice(&bar_params_tmp);
        Ok(())
    }

    pub fn pose_jacobian_active_with_workspace_into(
        &self,
        u: f64,
        side: Side,
        jac_ctrl_active: &mut [[[f64; 6]; 6]],
        ws: &mut DiffWorkspace<'_>,
    ) -> Result<(SE3, usize, [f64; 6]), LieError> {
        validate_param_in_domain(u, self.domain())?;
        let p = self.degree();
        let stride = p + 1;
        if jac_ctrl_active.len() < stride {
            return Err(LieError::OutputBufferTooSmall {
                required: stride,
                actual: jac_ctrl_active.len(),
            });
        }
        if !ws.matches(p, self.knots()) {
            return Err(LieError::InvalidKnotVector);
        }
        let n = self.num_control_poses() - 1;
        let span = find_span_side(n, p, u, self.knots(), side)?;
        ws.prepare_cum(span, u, 1)?;
        let cum = ws.spline_ws.cum_slice(1);
        let jet1 = se3_forward_tape(
            self.control_poses(),
            self.relative_twists(),
            p,
            span,
            1,
            cum,
            &mut ws.se3_tape,
            None,
        )?;

        ws.jac_se3[..stride].fill([[0.0; 6]; 6]);
        let base = span - p;
        let twists = self.relative_twists();
        let mut tail = SE3::identity();

        for j in (1..=p).rev() {
            let omega = twists[base + j - 1];
            let l0 = cum[j];
            let scaled = vec_scale(l0, &omega);
            let m_j = tail.inverse().adjoint();
            let jr = SE3::right_jacobian(&scaled).map_err(map_internal_err)?;
            let jr_inv = SE3::right_jacobian_inv(&omega).map_err(map_internal_err)?;
            let jl_inv = SE3::left_jacobian_inv(&omega).map_err(map_internal_err)?;
            let d_j = mat_scale(l0, &mat_mul(&m_j, &jr));
            let contrib_j = mat_mul(&d_j, &jr_inv);
            let contrib_prev = mat_mul(&d_j, &jl_inv);
            mat_add_assign(&mut ws.jac_se3[j], &contrib_j);
            mat_sub_assign(&mut ws.jac_se3[j - 1], &contrib_prev);
            tail = ws.se3_tape[j - 1].a_pose.compose(&tail);
        }

        let m_0 = tail.inverse().adjoint();
        mat_add_assign(&mut ws.jac_se3[0], &m_0);

        if !ws.jac_se3[..stride].iter().all(mat_all_finite) {
            return Err(LieError::Basis(BasisError::NumericalOverflow));
        }
        jac_ctrl_active[..stride].copy_from_slice(&ws.jac_se3[..stride]);
        Ok((jet1.pose, base, jet1.vel))
    }

    pub fn jet_jacobians_active_with_workspace_into(
        &self,
        u: f64,
        order: usize,
        side: Side,
        jac_ctrl_active: &mut [[[f64; 6]; 6]],
        ws: &mut DiffWorkspace<'_>,
    ) -> Result<(SE3Jet, usize, [f64; 6]), LieError> {
        validate_order(order)?;
        if order == 0 {
            let (pose, first, d_pose_du) =
                self.pose_jacobian_active_with_workspace_into(u, side, jac_ctrl_active, ws)?;
            let jet = SE3Jet {
                pose,
                vel: [0.0; 6],
                acc: [0.0; 6],
                jerk: [0.0; 6],
            };
            return Ok((jet, first, d_pose_du));
        }

        validate_param_in_domain(u, self.domain())?;
        let p = self.degree();
        let stride = p + 1;
        if jac_ctrl_active.len() < stride {
            return Err(LieError::OutputBufferTooSmall {
                required: stride,
                actual: jac_ctrl_active.len(),
            });
        }
        if !ws.matches(p, self.knots()) {
            return Err(LieError::InvalidKnotVector);
        }
        let n = self.num_control_poses() - 1;
        let span = find_span_side(n, p, u, self.knots(), side)?;
        let cum_order = order + 1;
        ws.prepare_cum(span, u, cum_order)?;
        let cum = ws.spline_ws.cum_slice(cum_order);
        let jet = se3_forward_tape(
            self.control_poses(),
            self.relative_twists(),
            p,
            span,
            order,
            cum,
            &mut ws.se3_tape,
            Some(&mut ws.se3_jacs),
        )?;

        ws.jac_se3[..stride].fill([[0.0; 6]; 6]);
        let mut dy_du = [0.0; 6];

        for row in 0..6 {
            let mut unit = [0.0; 6];
            unit[row] = 1.0;
            let mut cot = SE3JetCotangent::default();
            match order {
                1 => cot.vel = unit,
                2 => cot.acc = unit,
                3 => cot.jerk = unit,
                _ => unreachable!(),
            }
            let bar_u = se3_reverse_sweep(
                self.relative_twists(),
                p,
                span,
                order,
                cum,
                &ws.se3_tape,
                &ws.se3_jacs,
                &cot,
                &mut ws.bar_eta_se3,
            )?;
            dy_du[row] = bar_u;
            for k in 0..stride {
                ws.jac_se3[k][row] = ws.bar_eta_se3[k];
            }
        }

        if !vec_all_finite(&dy_du) || !ws.jac_se3[..stride].iter().all(mat_all_finite) {
            return Err(LieError::Basis(BasisError::NumericalOverflow));
        }
        jac_ctrl_active[..stride].copy_from_slice(&ws.jac_se3[..stride]);
        Ok((jet, span - p, dy_du))
    }

    pub fn pose_jacobian_csr(&self, params: &[f64]) -> Result<CsrMatrix, LieError> {
        self.jet_jacobian_csr(params, 0)
    }

    pub fn jet_jacobian_csr(&self, params: &[f64], order: usize) -> Result<CsrMatrix, LieError> {
        validate_order(order)?;
        let d = 6usize;
        let m = params.len();
        let num_ctrl = self.num_control_poses();
        let nrows = m
            .checked_mul(d)
            .ok_or(LieError::Basis(BasisError::InvalidRange {
                reason: "CSR row count overflows usize",
            }))?;
        let ncols = num_ctrl
            .checked_mul(d)
            .ok_or(LieError::Basis(BasisError::InvalidRange {
                reason: "CSR column count overflows usize",
            }))?;
        for &u in params {
            validate_param_in_domain(u, self.domain())?;
        }
        if m == 0 {
            return Ok(CsrMatrix {
                data: Vec::new(),
                indices: Vec::new(),
                indptr: vec![0],
                nrows: 0,
                ncols,
            });
        }

        let stride = self.degree() + 1;
        let row_nnz = stride
            .checked_mul(d)
            .ok_or(LieError::Basis(BasisError::InvalidRange {
                reason: "CSR row nnz overflows usize",
            }))?;
        let total_nnz =
            nrows
                .checked_mul(row_nnz)
                .ok_or(LieError::Basis(BasisError::InvalidRange {
                    reason: "CSR total nnz overflows usize",
                }))?;

        let mut data = Vec::with_capacity(total_nnz);
        let mut indices = Vec::with_capacity(total_nnz);
        let mut indptr = Vec::with_capacity(nrows + 1);
        indptr.push(0);

        let mut ws = self.diff_workspace()?;
        let mut blocks = vec![[[0.0; 6]; 6]; stride];

        for &u in params {
            let (_, first, _) = self.jet_jacobians_active_with_workspace_into(
                u,
                order,
                Side::Right,
                &mut blocks,
                &mut ws,
            )?;
            for row in 0..d {
                for (k, block) in blocks.iter().enumerate() {
                    let col_base = (first + k) * d;
                    for col in 0..d {
                        data.push(block[row][col]);
                        indices.push(col_base + col);
                    }
                }
                indptr.push(data.len());
            }
        }

        Ok(CsrMatrix {
            data,
            indices,
            indptr,
            nrows,
            ncols,
        })
    }
}
