#[cfg(feature = "parallel")]
use rayon::prelude::*;
use rtgeomdl_basis::basis::{find_span_side, Side};
use rtgeomdl_basis::knot::generate_uniform;

use crate::error::LieError;
use crate::lie::mat::vec3_all_finite;
use crate::lie::so3::SO3;
#[cfg(feature = "parallel")]
use crate::spline::cumulative::PARALLEL_BATCH_THRESHOLD;
use crate::spline::cumulative::{
    build_uniform_open_knots, eval_cumulative_stack, validate_order, validate_param_in_domain,
    validate_spline_inputs, SplineWorkspace, MAX_SPLINE_DERIV_ORDER, STACK_DEGREE_LIMIT,
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SO3Jet {
    pub pose: SO3,
    pub vel: [f64; 3],
    pub acc: [f64; 3],
    pub jerk: [f64; 3],
}

impl SO3Jet {
    #[inline]
    pub fn spatial_vel(&self) -> [f64; 3] {
        self.pose.act(&self.vel)
    }

    #[inline]
    pub fn spatial_acc(&self) -> [f64; 3] {
        self.pose.act(&self.acc)
    }

    #[inline]
    pub fn spatial_jerk(&self) -> [f64; 3] {
        let br = SO3::lie_bracket(&self.vel, &self.acc);
        let combined = [
            self.jerk[0] + br[0],
            self.jerk[1] + br[1],
            self.jerk[2] + br[2],
        ];
        self.pose.act(&combined)
    }

    #[inline]
    pub fn time_derivatives(
        &self,
        s_dot: f64,
        s_ddot: f64,
        s_dddot: f64,
    ) -> ([f64; 3], [f64; 3], [f64; 3]) {
        let s_dot2 = s_dot * s_dot;
        let s_dot3 = s_dot2 * s_dot;
        let three_sd_sdd = 3.0 * s_dot * s_ddot;
        let vel_t = [
            self.vel[0] * s_dot,
            self.vel[1] * s_dot,
            self.vel[2] * s_dot,
        ];
        let acc_t = [
            self.vel[0] * s_ddot + self.acc[0] * s_dot2,
            self.vel[1] * s_ddot + self.acc[1] * s_dot2,
            self.vel[2] * s_ddot + self.acc[2] * s_dot2,
        ];
        let jerk_t = [
            self.vel[0] * s_dddot + self.acc[0] * three_sd_sdd + self.jerk[0] * s_dot3,
            self.vel[1] * s_dddot + self.acc[1] * three_sd_sdd + self.jerk[1] * s_dot3,
            self.vel[2] * s_dddot + self.acc[2] * three_sd_sdd + self.jerk[2] * s_dot3,
        ];
        (vel_t, acc_t, jerk_t)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SO3Spline {
    degree: usize,
    knots: Vec<f64>,
    control_poses: Vec<SO3>,
    relative_twists: Vec<[f64; 3]>,
    domain: (f64, f64),
}

impl SO3Spline {
    pub fn new(degree: usize, knots: Vec<f64>, control_poses: Vec<SO3>) -> Result<Self, LieError> {
        let domain = validate_spline_inputs(degree, &knots, control_poses.len())?;
        let mut relative_twists = Vec::with_capacity(control_poses.len() - 1);
        for pair in control_poses.windows(2) {
            relative_twists.push(pair[1].rminus(&pair[0]));
        }
        Ok(Self {
            degree,
            knots,
            control_poses,
            relative_twists,
            domain,
        })
    }

    pub fn uniform_clamped(degree: usize, control_poses: Vec<SO3>) -> Result<Self, LieError> {
        if degree == 0 {
            return Err(LieError::InvalidDegree { degree });
        }
        let min_required = degree
            .checked_add(1)
            .ok_or(LieError::InvalidDegree { degree })?;
        if control_poses.len() < min_required {
            return Err(LieError::InsufficientControlPoses {
                min_required,
                actual: control_poses.len(),
            });
        }
        let _ = control_poses
            .len()
            .checked_add(degree)
            .and_then(|v| v.checked_add(1))
            .ok_or(LieError::InvalidDegree { degree })?;
        let knots = generate_uniform(degree, control_poses.len())?;
        Self::new(degree, knots, control_poses)
    }

    pub fn uniform_open(
        degree: usize,
        control_poses: Vec<SO3>,
        dt: f64,
        t0: f64,
    ) -> Result<Self, LieError> {
        let knots = build_uniform_open_knots(degree, control_poses.len(), dt, t0)?;
        Self::new(degree, knots, control_poses)
    }

    #[inline]
    pub fn degree(&self) -> usize {
        self.degree
    }

    #[inline]
    pub fn knots(&self) -> &[f64] {
        &self.knots
    }

    #[inline]
    pub fn control_poses(&self) -> &[SO3] {
        &self.control_poses
    }

    #[inline]
    pub fn relative_twists(&self) -> &[[f64; 3]] {
        &self.relative_twists
    }

    #[inline]
    pub fn domain(&self) -> (f64, f64) {
        self.domain
    }

    #[inline]
    pub fn num_control_poses(&self) -> usize {
        self.control_poses.len()
    }

    #[cfg(all(feature = "diff", feature = "linalg"))]
    pub(crate) fn set_control_poses(&mut self, control_poses: &[SO3]) -> Result<(), LieError> {
        if control_poses.len() != self.control_poses.len() {
            return Err(LieError::DimensionMismatch {
                expected: self.control_poses.len(),
                actual: control_poses.len(),
            });
        }
        self.control_poses.copy_from_slice(control_poses);
        for (dst, pair) in self
            .relative_twists
            .iter_mut()
            .zip(self.control_poses.windows(2))
        {
            *dst = pair[1].rminus(&pair[0]);
        }
        Ok(())
    }

    pub fn workspace(&self) -> Result<SplineWorkspace<'_>, LieError> {
        SplineWorkspace::new(&self.knots, self.degree)
    }

    #[inline]
    fn eval_jet_from_cum(
        &self,
        span: usize,
        max_order: usize,
        cum: &[f64],
    ) -> Result<SO3Jet, LieError> {
        let p = self.degree;
        let stride = p + 1;
        let base = span - p;
        let mut pose = self.control_poses[base];
        let mut xi = [0.0; 3];
        let mut dxi = [0.0; 3];
        let mut ddxi = [0.0; 3];

        for j in 1..=p {
            let omega = self.relative_twists[base + j - 1];
            let l0 = cum[j];
            let scaled = [l0 * omega[0], l0 * omega[1], l0 * omega[2]];
            let a_j = SO3::exp(&scaled)?;
            pose = pose.compose(&a_j);

            if max_order >= 1 {
                let a_inv = a_j.inverse();
                let l1 = cum[stride + j];
                let a_vec = a_inv.act(&xi);
                let next_xi = [
                    a_vec[0] + l1 * omega[0],
                    a_vec[1] + l1 * omega[1],
                    a_vec[2] + l1 * omega[2],
                ];

                if max_order >= 2 {
                    let l2 = cum[2 * stride + j];
                    let b_vec = a_inv.act(&dxi);
                    let ad_a = SO3::lie_bracket(&omega, &a_vec);
                    let da_vec = [
                        b_vec[0] - l1 * ad_a[0],
                        b_vec[1] - l1 * ad_a[1],
                        b_vec[2] - l1 * ad_a[2],
                    ];
                    let next_dxi = [
                        da_vec[0] + l2 * omega[0],
                        da_vec[1] + l2 * omega[1],
                        da_vec[2] + l2 * omega[2],
                    ];

                    if max_order >= 3 {
                        let l3 = cum[3 * stride + j];
                        let c_vec = a_inv.act(&ddxi);
                        let ad_b = SO3::lie_bracket(&omega, &b_vec);
                        let ad_da = SO3::lie_bracket(&omega, &da_vec);
                        let dda_vec = [
                            c_vec[0] - l1 * ad_b[0] - l2 * ad_a[0] - l1 * ad_da[0],
                            c_vec[1] - l1 * ad_b[1] - l2 * ad_a[1] - l1 * ad_da[1],
                            c_vec[2] - l1 * ad_b[2] - l2 * ad_a[2] - l1 * ad_da[2],
                        ];
                        ddxi = [
                            dda_vec[0] + l3 * omega[0],
                            dda_vec[1] + l3 * omega[1],
                            dda_vec[2] + l3 * omega[2],
                        ];
                    }
                    dxi = next_dxi;
                }
                xi = next_xi;
            }
        }

        if !pose.quaternion().iter().all(|x| x.is_finite())
            || (max_order >= 1 && !vec3_all_finite(&xi))
            || (max_order >= 2 && !vec3_all_finite(&dxi))
            || (max_order >= 3 && !vec3_all_finite(&ddxi))
        {
            return Err(LieError::NumericalOverflow);
        }

        Ok(SO3Jet {
            pose,
            vel: xi,
            acc: dxi,
            jerk: ddxi,
        })
    }

    pub fn eval_jet_with_workspace(
        &self,
        u: f64,
        max_order: usize,
        side: Side,
        ws: &mut SplineWorkspace<'_>,
    ) -> Result<SO3Jet, LieError> {
        validate_order(max_order)?;
        validate_param_in_domain(u, self.domain)?;
        if !ws.matches(self.degree, &self.knots) {
            return Err(LieError::InvalidKnotVector);
        }
        let n = self.control_poses.len() - 1;
        let span = find_span_side(n, self.degree, u, &self.knots, side)?;
        let cum = ws.eval_cumulative(span, u, max_order)?;
        self.eval_jet_from_cum(span, max_order, cum)
    }

    pub fn eval_with_workspace(
        &self,
        u: f64,
        ws: &mut SplineWorkspace<'_>,
    ) -> Result<SO3, LieError> {
        Ok(self.eval_jet_with_workspace(u, 0, Side::Right, ws)?.pose)
    }

    pub fn eval_jet(&self, u: f64, max_order: usize) -> Result<SO3Jet, LieError> {
        validate_order(max_order)?;
        validate_param_in_domain(u, self.domain)?;
        if self.degree <= STACK_DEGREE_LIMIT {
            let n = self.control_poses.len() - 1;
            let span = find_span_side(n, self.degree, u, &self.knots, Side::Right)?;
            let mut cum = [0.0; (MAX_SPLINE_DERIV_ORDER + 1) * (STACK_DEGREE_LIMIT + 1)];
            eval_cumulative_stack(span, u, self.degree, max_order, &self.knots, &mut cum)?;
            let required = (max_order + 1) * (self.degree + 1);
            self.eval_jet_from_cum(span, max_order, &cum[..required])
        } else {
            let mut ws = self.workspace()?;
            self.eval_jet_with_workspace(u, max_order, Side::Right, &mut ws)
        }
    }

    pub fn eval(&self, u: f64) -> Result<SO3, LieError> {
        Ok(self.eval_jet(u, 0)?.pose)
    }

    pub fn eval_jets_batch_with_workspace_into(
        &self,
        params: &[f64],
        max_order: usize,
        out: &mut [SO3Jet],
        ws: &mut SplineWorkspace<'_>,
    ) -> Result<(), LieError> {
        validate_order(max_order)?;
        if out.len() < params.len() {
            return Err(LieError::OutputBufferTooSmall {
                required: params.len(),
                actual: out.len(),
            });
        }
        if !ws.matches(self.degree, &self.knots) {
            return Err(LieError::InvalidKnotVector);
        }
        for &u in params {
            validate_param_in_domain(u, self.domain)?;
        }
        for (&u, dst) in params.iter().zip(out.iter_mut()) {
            *dst = self.eval_jet_with_workspace(u, max_order, Side::Right, ws)?;
        }
        Ok(())
    }

    pub fn eval_jets_batch_into(
        &self,
        params: &[f64],
        max_order: usize,
        out: &mut [SO3Jet],
    ) -> Result<(), LieError> {
        validate_order(max_order)?;
        if out.len() < params.len() {
            return Err(LieError::OutputBufferTooSmall {
                required: params.len(),
                actual: out.len(),
            });
        }
        if params.is_empty() {
            return Ok(());
        }
        for &u in params {
            validate_param_in_domain(u, self.domain)?;
        }
        #[cfg(feature = "parallel")]
        if params.len() >= PARALLEL_BATCH_THRESHOLD {
            let chunk_size = 64usize;
            return params
                .par_chunks(chunk_size)
                .zip(out[..params.len()].par_chunks_mut(chunk_size))
                .try_for_each_init(
                    || self.workspace(),
                    |ws_res, (p_chunk, o_chunk)| {
                        let ws = match ws_res {
                            Ok(ws) => ws,
                            Err(err) => return Err(err.clone()),
                        };
                        for (&u, dst) in p_chunk.iter().zip(o_chunk.iter_mut()) {
                            *dst = self.eval_jet_with_workspace(u, max_order, Side::Right, ws)?;
                        }
                        Ok(())
                    },
                );
        }
        if self.degree <= STACK_DEGREE_LIMIT {
            for (&u, dst) in params.iter().zip(out.iter_mut()) {
                *dst = self.eval_jet(u, max_order)?;
            }
            Ok(())
        } else {
            let mut ws = self.workspace()?;
            self.eval_jets_batch_with_workspace_into(params, max_order, out, &mut ws)
        }
    }

    pub fn eval_batch_into(&self, params: &[f64], out: &mut [SO3]) -> Result<(), LieError> {
        if out.len() < params.len() {
            return Err(LieError::OutputBufferTooSmall {
                required: params.len(),
                actual: out.len(),
            });
        }
        if params.is_empty() {
            return Ok(());
        }
        for &u in params {
            validate_param_in_domain(u, self.domain)?;
        }
        #[cfg(feature = "parallel")]
        if params.len() >= PARALLEL_BATCH_THRESHOLD {
            let chunk_size = 64usize;
            return params
                .par_chunks(chunk_size)
                .zip(out[..params.len()].par_chunks_mut(chunk_size))
                .try_for_each_init(
                    || self.workspace(),
                    |ws_res, (p_chunk, o_chunk)| {
                        let ws = match ws_res {
                            Ok(ws) => ws,
                            Err(err) => return Err(err.clone()),
                        };
                        for (&u, dst) in p_chunk.iter().zip(o_chunk.iter_mut()) {
                            *dst = self.eval_with_workspace(u, ws)?;
                        }
                        Ok(())
                    },
                );
        }
        if self.degree <= STACK_DEGREE_LIMIT {
            for (&u, dst) in params.iter().zip(out.iter_mut()) {
                *dst = self.eval(u)?;
            }
            Ok(())
        } else {
            let mut ws = self.workspace()?;
            for (&u, dst) in params.iter().zip(out.iter_mut()) {
                *dst = self.eval_with_workspace(u, &mut ws)?;
            }
            Ok(())
        }
    }
}
