use super::cumulative::{build_uniform_open_knots, validate_order};
use crate::{LieError, SE3Jet, SO3Spline, Side, SplineWorkspace, SE3, SO3};
use rtgeomdl_basis::basis::find_span_side;

type Derivatives = ([f64; 6], [f64; 6], [f64; 6]);

#[derive(Clone, Debug, PartialEq)]
pub struct SplitSE3Spline {
    rotation: SO3Spline,
    controls: Vec<SE3>,
}
fn join([a, b, c]: [f64; 3], [d, e, f]: [f64; 3]) -> [f64; 6] {
    [a, b, c, d, e, f]
}

impl SplitSE3Spline {
    pub fn new(degree: usize, knots: Vec<f64>, controls: Vec<SE3>) -> Result<Self, LieError> {
        let rotation = SO3Spline::new(degree, knots, controls.iter().map(SE3::rotation).collect())?;
        Ok(Self { rotation, controls })
    }
    pub fn uniform_open(
        degree: usize,
        controls: Vec<SE3>,
        dt: f64,
        t0: f64,
    ) -> Result<Self, LieError> {
        Self::new(
            degree,
            build_uniform_open_knots(degree, controls.len(), dt, t0)?,
            controls,
        )
    }
    pub fn uniform_clamped(degree: usize, controls: Vec<SE3>) -> Result<Self, LieError> {
        Self::new(
            degree,
            crate::uniform_clamped_knots(degree, controls.len())?,
            controls,
        )
    }
    pub fn ctrl_poses(&self) -> &[SE3] {
        &self.controls
    }
    pub fn control_poses(&self) -> &[SE3] {
        &self.controls
    }
    pub fn knots(&self) -> &[f64] {
        self.rotation.knots()
    }
    pub fn degree(&self) -> usize {
        self.rotation.degree()
    }
    pub fn so3_spline(&self) -> &SO3Spline {
        &self.rotation
    }
    pub fn workspace(&self) -> Result<SplineWorkspace<'_>, LieError> {
        self.rotation.workspace()
    }
    pub fn eval_jet(&self, u: f64, order: usize) -> Result<SE3Jet, LieError> {
        self.eval_jet_with_workspace(u, order, Side::Right, &mut self.workspace()?)
    }
    pub fn eval_jet_with_workspace(
        &self,
        u: f64,
        order: usize,
        side: Side,
        ws: &mut SplineWorkspace<'_>,
    ) -> Result<SE3Jet, LieError> {
        self.eval_jet_with_workspace_in_frame(u, order, side, super::TwistFrame::Body, ws)
    }

    pub fn eval_jet_with_workspace_in_frame(
        &self,
        u: f64,
        order: usize,
        side: Side,
        frame: super::TwistFrame,
        ws: &mut SplineWorkspace<'_>,
    ) -> Result<SE3Jet, LieError> {
        let r = self.rotation.eval_jet_with_workspace(u, order, side, ws)?;
        let p = self.degree();
        let span = find_span_side(self.controls.len() - 1, p, u, self.knots(), side)?;
        let mut rows = [[0.; 3]; 4];
        for (row, cum) in rows.iter_mut().zip(ws.cum_slice(order).chunks_exact(p + 1)) {
            for (i, control) in self.controls[span - p..=span].iter().enumerate() {
                let weight = cum[i] - cum.get(i + 1).copied().unwrap_or(0.);
                for (x, t) in row.iter_mut().zip(control.translation()) {
                    *x = weight.mul_add(t, *x)
                }
            }
        }
        let [t, dt, ddt, dddt] = rows;
        if frame == super::TwistFrame::World {
            if rows.iter().flatten().any(|x| !x.is_finite()) {
                return Err(LieError::NumericalOverflow);
            }
            let r = r.in_frame(frame, order)?;
            return Ok(SE3Jet {
                pose: SE3::from_rot_trans(r.pose, t)?,
                vel: join(dt, r.vel),
                acc: join(ddt, r.acc),
                jerk: join(dddt, r.jerk),
            });
        }
        let inv = r.pose.inverse();
        let v = inv.act(&dt);
        let cross = SO3::lie_bracket;
        let wv = cross(&r.vel, &v);
        let mut a = inv.act(&ddt);
        let mut j = inv.act(&dddt);
        if order >= 2 {
            for i in 0..3 {
                a[i] -= wv[i]
            }
        }
        if order >= 3 {
            let av = cross(&r.acc, &v);
            let wa = cross(&r.vel, &a);
            let wwv = cross(&r.vel, &wv);
            for i in 0..3 {
                j[i] -= av[i] + 2. * wa[i] + wwv[i]
            }
        }
        if [t, v, a, j].iter().flatten().any(|x| !x.is_finite()) {
            return Err(LieError::NumericalOverflow);
        }
        SE3Jet {
            pose: SE3::from_rot_trans(r.pose, t)?,
            vel: join(v, r.vel),
            acc: join(a, r.acc),
            jerk: join(j, r.jerk),
        }
        .in_frame(frame, order)
    }
    pub fn eval_jets_batch_with_workspace_into(
        &self,
        params: &[f64],
        order: usize,
        out: &mut [SE3Jet],
        ws: &mut SplineWorkspace<'_>,
    ) -> Result<(), LieError> {
        validate_order(order)?;
        if out.len() < params.len() {
            return Err(LieError::DimensionMismatch {
                expected: params.len(),
                actual: out.len(),
            });
        }
        for &u in params {
            self.eval_jet_with_workspace(u, order, Side::Right, ws)?;
        }
        for (&u, dst) in params.iter().zip(out) {
            *dst = self.eval_jet_with_workspace(u, order, Side::Right, ws)?;
        }
        Ok(())
    }
}

impl SplitSE3Spline {
    pub fn num_control_poses(&self) -> usize {
        self.controls.len()
    }
    pub fn domain(&self) -> (f64, f64) {
        self.rotation.domain()
    }
    pub fn time_derivatives(
        &self,
        u: f64,
        s_dot: f64,
        s_ddot: f64,
        s_dddot: f64,
    ) -> Result<Derivatives, LieError> {
        if ![s_dot, s_ddot, s_dddot].iter().all(|v| v.is_finite()) {
            return Err(LieError::NonFiniteInput);
        }
        let out = self
            .eval_jet(u, 3)?
            .time_derivatives(s_dot, s_ddot, s_dddot);
        if ![out.0, out.1, out.2]
            .iter()
            .flatten()
            .all(|x| x.is_finite())
        {
            return Err(LieError::NumericalOverflow);
        }
        Ok(out)
    }
}
