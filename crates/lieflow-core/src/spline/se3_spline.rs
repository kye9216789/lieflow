#[cfg(feature = "parallel")]
use rayon::prelude::*;
use rtgeomdl_basis::basis::{find_span_side, Side};
use rtgeomdl_basis::knot::generate_uniform;

use crate::error::LieError;
use crate::lie::mat::{vec3_all_finite, vec6_all_finite};
use crate::lie::se3::SE3;
#[cfg(feature = "parallel")]
use crate::spline::cumulative::PARALLEL_BATCH_THRESHOLD;
use crate::spline::cumulative::{
    build_uniform_open_knots, eval_cumulative_stack, validate_order, validate_param_in_domain,
    validate_spline_inputs, SplineWorkspace, MAX_SPLINE_DERIV_ORDER, STACK_DEGREE_LIMIT,
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SE3Jet {
    pub pose: SE3,
    pub vel: [f64; 6],
    pub acc: [f64; 6],
    pub jerk: [f64; 6],
}

impl SE3Jet {
    #[inline]
    pub fn spatial_vel(&self) -> [f64; 6] {
        self.pose.adjoint_apply(&self.vel)
    }

    #[inline]
    pub fn spatial_acc(&self) -> [f64; 6] {
        self.pose.adjoint_apply(&self.acc)
    }

    #[inline]
    pub fn spatial_jerk(&self) -> [f64; 6] {
        let br = SE3::lie_bracket(&self.vel, &self.acc);
        let combined = [
            self.jerk[0] + br[0],
            self.jerk[1] + br[1],
            self.jerk[2] + br[2],
            self.jerk[3] + br[3],
            self.jerk[4] + br[4],
            self.jerk[5] + br[5],
        ];
        self.pose.adjoint_apply(&combined)
    }

    #[inline]
    pub fn time_derivatives(
        &self,
        s_dot: f64,
        s_ddot: f64,
        s_dddot: f64,
    ) -> ([f64; 6], [f64; 6], [f64; 6]) {
        let s_dot2 = s_dot * s_dot;
        let s_dot3 = s_dot2 * s_dot;
        let three_sd_sdd = 3.0 * s_dot * s_ddot;
        let mut vel_t = [0.0; 6];
        let mut acc_t = [0.0; 6];
        let mut jerk_t = [0.0; 6];
        for i in 0..6 {
            vel_t[i] = self.vel[i] * s_dot;
            acc_t[i] = self.vel[i] * s_ddot + self.acc[i] * s_dot2;
            jerk_t[i] = self.vel[i] * s_dddot + self.acc[i] * three_sd_sdd + self.jerk[i] * s_dot3;
        }
        (vel_t, acc_t, jerk_t)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SE3Spline {
    degree: usize,
    knots: Vec<f64>,
    control_poses: Vec<SE3>,
    relative_twists: Vec<[f64; 6]>,
    domain: (f64, f64),
}

impl SE3Spline {
    pub fn new(degree: usize, knots: Vec<f64>, control_poses: Vec<SE3>) -> Result<Self, LieError> {
        let domain = validate_spline_inputs(degree, &knots, control_poses.len())?;
        let mut relative_twists = Vec::with_capacity(control_poses.len() - 1);
        for pair in control_poses.windows(2) {
            relative_twists.push(pair[1].rminus(&pair[0])?);
        }
        Ok(Self {
            degree,
            knots,
            control_poses,
            relative_twists,
            domain,
        })
    }

    pub fn uniform_clamped(degree: usize, control_poses: Vec<SE3>) -> Result<Self, LieError> {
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
        control_poses: Vec<SE3>,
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
    pub fn control_poses(&self) -> &[SE3] {
        &self.control_poses
    }

    #[inline]
    pub fn relative_twists(&self) -> &[[f64; 6]] {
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
    pub(crate) fn set_control_poses(&mut self, control_poses: &[SE3]) -> Result<(), LieError> {
        if control_poses.len() != self.control_poses.len() {
            return Err(LieError::DimensionMismatch {
                expected: self.control_poses.len(),
                actual: control_poses.len(),
            });
        }
        for (idx, pair) in control_poses.windows(2).enumerate() {
            let twist = pair[1].rminus(&pair[0])?;
            self.relative_twists[idx] = twist;
        }
        self.control_poses.copy_from_slice(control_poses);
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
    ) -> Result<SE3Jet, LieError> {
        let p = self.degree;
        let stride = p + 1;
        let base = span - p;
        let mut pose = self.control_poses[base];
        let mut xi = [0.0; 6];
        let mut dxi = [0.0; 6];
        let mut ddxi = [0.0; 6];

        for j in 1..=p {
            let omega = self.relative_twists[base + j - 1];
            let l0 = cum[j];
            let scaled = [
                l0 * omega[0],
                l0 * omega[1],
                l0 * omega[2],
                l0 * omega[3],
                l0 * omega[4],
                l0 * omega[5],
            ];
            let a_j = SE3::exp(&scaled)?;
            pose = pose.compose(&a_j);

            if max_order >= 1 {
                let l1 = cum[stride + j];
                let a_vec = a_j.adjoint_inv_apply(&xi);
                let mut next_xi = [0.0; 6];
                for k in 0..6 {
                    next_xi[k] = a_vec[k] + l1 * omega[k];
                }

                if max_order >= 2 {
                    let l2 = cum[2 * stride + j];
                    let b_vec = a_j.adjoint_inv_apply(&dxi);
                    let ad_a = SE3::lie_bracket(&omega, &a_vec);
                    let mut da_vec = [0.0; 6];
                    let mut next_dxi = [0.0; 6];
                    for k in 0..6 {
                        da_vec[k] = b_vec[k] - l1 * ad_a[k];
                        next_dxi[k] = da_vec[k] + l2 * omega[k];
                    }

                    if max_order >= 3 {
                        let l3 = cum[3 * stride + j];
                        let c_vec = a_j.adjoint_inv_apply(&ddxi);
                        let ad_b = SE3::lie_bracket(&omega, &b_vec);
                        let ad_da = SE3::lie_bracket(&omega, &da_vec);
                        for k in 0..6 {
                            let dda_k = c_vec[k] - l1 * ad_b[k] - l2 * ad_a[k] - l1 * ad_da[k];
                            ddxi[k] = dda_k + l3 * omega[k];
                        }
                    }
                    dxi = next_dxi;
                }
                xi = next_xi;
            }
        }

        if !vec3_all_finite(&pose.translation())
            || !pose.rotation().quaternion().iter().all(|x| x.is_finite())
            || (max_order >= 1 && !vec6_all_finite(&xi))
            || (max_order >= 2 && !vec6_all_finite(&dxi))
            || (max_order >= 3 && !vec6_all_finite(&ddxi))
        {
            return Err(LieError::NumericalOverflow);
        }

        Ok(SE3Jet {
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
    ) -> Result<SE3Jet, LieError> {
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
    ) -> Result<SE3, LieError> {
        Ok(self.eval_jet_with_workspace(u, 0, Side::Right, ws)?.pose)
    }

    pub fn eval_jet(&self, u: f64, max_order: usize) -> Result<SE3Jet, LieError> {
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

    pub fn eval(&self, u: f64) -> Result<SE3, LieError> {
        Ok(self.eval_jet(u, 0)?.pose)
    }

    pub fn eval_jets_batch_with_workspace_into(
        &self,
        params: &[f64],
        max_order: usize,
        out: &mut [SE3Jet],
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
        out: &mut [SE3Jet],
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

    pub fn eval_batch_into(&self, params: &[f64], out: &mut [SE3]) -> Result<(), LieError> {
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
