use crate::lie::mat::{vec3_add as add, vec3_cross as cross, vec3_sub as sub};
use crate::spline::cumulative::validate_order;
use crate::{
    DiffWorkspace, LieError, SE3Jet, SE3JetCotangent, SE3JetTangent, SO3JetCotangent, Side,
    SplitSE3Spline,
};
use rtgeomdl_basis::basis::find_span_side;

type V = [f64; 3];
type Rows = [V; 4];
fn linear(x: [f64; 6]) -> V {
    [x[0], x[1], x[2]]
}
fn angular(x: [f64; 6]) -> V {
    [x[3], x[4], x[5]]
}
fn join([a, b, c]: V, [d, e, f]: V) -> [f64; 6] {
    [a, b, c, d, e, f]
}
fn weight(cum: &[f64], p: usize, r: usize, i: usize) -> f64 {
    let j = r * (p + 1) + i;
    cum[j] - if i == p { 0. } else { cum[j + 1] }
}
fn vary(jet: &SE3Jet, order: usize, dp: Rows, dr: Rows) -> Rows {
    let inv = jet.pose.rotation().inverse();
    let [theta, dw, da, _] = dr;
    let w = angular(jet.vel);
    let alpha = angular(jet.acc);
    let mut result = [[0.; 3]; 4];
    result[0] = dp[0];
    let v = linear(jet.vel);
    let a = linear(jet.acc);
    let wv = cross(&w, &v);
    let twice = |x: V| add(&x, &x);
    let diff = |x: V, dx: V, y: V, dy: V| add(&cross(&dx, &y), &cross(&x, &dy));
    if order > 0 {
        result[1] = sub(&inv.act(&dp[1]), &cross(&theta, &v))
    }
    if order > 1 {
        let dwv = diff(w, dw, v, result[1]);
        result[2] = sub(&sub(&inv.act(&dp[2]), &cross(&theta, &add(&a, &wv))), &dwv);
        if order > 2 {
            let b = add(
                &linear(jet.jerk),
                &add(
                    &cross(&alpha, &v),
                    &add(&twice(cross(&w, &a)), &cross(&w, &wv)),
                ),
            );
            let db = add(
                &diff(alpha, da, v, result[1]),
                &add(&twice(diff(w, dw, a, result[2])), &diff(w, dw, wv, dwv)),
            );
            result[3] = sub(&sub(&inv.act(&dp[3]), &cross(&theta, &b)), &db);
        }
    }
    result
}
impl SplitSE3Spline {
    pub fn diff_workspace(&self) -> Result<DiffWorkspace<'_>, LieError> {
        self.so3_spline().diff_workspace()
    }
    pub fn jvp_jet(
        &self,
        u: f64,
        order: usize,
        d: &[[f64; 6]],
        du: f64,
    ) -> Result<(SE3Jet, SE3JetTangent), LieError> {
        self.jvp_jet_with_workspace(u, order, Side::Right, d, du, &mut self.diff_workspace()?)
    }
    pub fn jvp_jet_with_workspace(
        &self,
        u: f64,
        order: usize,
        side: Side,
        d: &[[f64; 6]],
        du: f64,
        ws: &mut DiffWorkspace<'_>,
    ) -> Result<(SE3Jet, SE3JetTangent), LieError> {
        let jet = self.eval_jet_with_workspace(u, order, side, &mut ws.spline_ws)?;
        let n = self.ctrl_poses().len();
        if d.len() != n {
            return Err(LieError::DimensionMismatch {
                expected: n,
                actual: d.len(),
            });
        }
        if !d.iter().flatten().all(|x| x.is_finite()) {
            return Err(LieError::NonFiniteInput);
        }
        let mut angles = std::mem::take(&mut ws.batch_bar_so3);
        for (x, &dx) in angles.iter_mut().zip(d) {
            *x = angular(dx)
        }
        let result = self
            .so3_spline()
            .jvp_jet_with_workspace(u, order, side, &angles, du, ws);
        ws.batch_bar_so3 = angles;
        let (_, dr) = result?;
        let p = self.degree();
        let first = find_span_side(n - 1, p, u, self.knots(), side)? - p;
        let cum = ws.spline_ws.cum_slice(order + 1);
        let mut dp = [[0.; 3]; 4];
        for (r, row) in dp.iter_mut().enumerate().take(order + 1) {
            for i in 0..=p {
                let t = self.ctrl_poses()[first + i].translation();
                let w = weight(cum, p, r, i);
                let dw = weight(cum, p, r + 1, i) * du;
                for j in 0..3 {
                    row[j] += w * d[first + i][j] + dw * t[j]
                }
            }
        }
        let y = vary(&jet, order, dp, [dr.pose, dr.vel, dr.acc, dr.jerk]);
        if !y.iter().flatten().all(|v| v.is_finite()) {
            return Err(LieError::NumericalOverflow);
        }
        Ok((
            jet,
            SE3JetTangent {
                pose: join(y[0], dr.pose),
                vel: join(y[1], dr.vel),
                acc: join(y[2], dr.acc),
                jerk: join(y[3], dr.jerk),
            },
        ))
    }
    pub fn vjp_jet_active_with_workspace_into(
        &self,
        u: f64,
        order: usize,
        side: Side,
        bar: &SE3JetCotangent,
        out: &mut [[f64; 6]],
        ws: &mut DiffWorkspace<'_>,
    ) -> Result<(SE3Jet, usize, f64), LieError> {
        let jet = self.eval_jet_with_workspace(u, order, side, &mut ws.spline_ws)?;
        let p = self.degree();
        if out.len() <= p {
            return Err(LieError::OutputBufferTooSmall {
                required: p + 1,
                actual: out.len(),
            });
        }
        let rows = [bar.pose, bar.vel, bar.acc, bar.jerk];
        if !rows.iter().flatten().all(|x| x.is_finite()) {
            return Err(LieError::NonFiniteInput);
        }
        let mut bp = [[0.; 3]; 4];
        let mut br = rows.map(angular);
        let project = |dy: Rows| {
            dy.iter()
                .zip(rows)
                .map(|(x, b)| super::la::vec_dot(x, &linear(b)))
                .sum::<f64>()
        };
        for r in 0..=order {
            for j in 0..3 {
                let mut seed = [[0.; 3]; 4];
                seed[r][j] = 1.;
                bp[r][j] = project(vary(&jet, order, seed, [[0.; 3]; 4]));
                br[r][j] += project(vary(&jet, order, [[0.; 3]; 4], seed));
            }
        }
        if !bp.iter().chain(&br).flatten().all(|v| v.is_finite()) {
            return Err(LieError::NumericalOverflow);
        }
        let cot = SO3JetCotangent {
            pose: br[0],
            vel: br[1],
            acc: br[2],
            jerk: br[3],
        };
        let mut angles = std::mem::take(&mut ws.batch_bar_so3);
        let result = self.so3_spline().vjp_jet_active_with_workspace_into(
            u,
            order,
            side,
            &cot,
            &mut angles,
            ws,
        );
        ws.batch_bar_so3 = angles;
        let (_, first, mut gu) = result?;
        let cum = ws.spline_ws.cum_slice(order + 1);
        for i in 0..=p {
            let mut g = [0.; 3];
            let t = self.ctrl_poses()[first + i].translation();
            for (r, b) in bp.iter().enumerate().take(order + 1) {
                let w = weight(cum, p, r, i);
                for j in 0..3 {
                    g[j] += w * b[j]
                }
                gu += weight(cum, p, r + 1, i) * super::la::vec_dot(&t, b);
            }
            ws.bar_eta_se3[i] = join(g, ws.batch_bar_so3[i]);
        }
        if !gu.is_finite() || !ws.bar_eta_se3.iter().flatten().all(|x| x.is_finite()) {
            return Err(LieError::NumericalOverflow);
        }
        out[..=p].copy_from_slice(&ws.bar_eta_se3);
        Ok((jet, first, gu))
    }
    pub fn vjp_jet(
        &self,
        u: f64,
        order: usize,
        bar: &SE3JetCotangent,
    ) -> Result<(SE3Jet, Vec<[f64; 6]>, f64), LieError> {
        let mut out = vec![[0.; 6]; self.ctrl_poses().len()];
        let (jet, first, gu) = self.vjp_jet_active_with_workspace_into(
            u,
            order,
            Side::Right,
            bar,
            &mut out,
            &mut self.diff_workspace()?,
        )?;
        out.copy_within(..=self.degree(), first);
        out[..first].fill([0.; 6]);
        Ok((jet, out, gu))
    }
    pub fn vjp_jets_batch_with_workspace_into(
        &self,
        params: &[f64],
        order: usize,
        bars: &[SE3JetCotangent],
        ctrl: &mut [[f64; 6]],
        gu: &mut [f64],
        ws: &mut DiffWorkspace<'_>,
    ) -> Result<(), LieError> {
        validate_order(order)?;
        let n = self.ctrl_poses().len();
        for (expected, actual) in [
            (params.len(), bars.len()),
            (params.len(), gu.len()),
            (n, ctrl.len()),
        ] {
            if expected != actual {
                return Err(LieError::DimensionMismatch { expected, actual });
            }
        }
        if !ws.matches(self.degree(), self.knots()) {
            return Err(LieError::InvalidKnotVector);
        }
        let mut accum = std::mem::take(&mut ws.batch_bar_se3);
        let result = (|| {
            for pass in 0..2 {
                accum.fill([0.; 6]);
                for (i, (&u, b)) in params.iter().zip(bars).enumerate() {
                    let mut active = std::mem::take(&mut ws.split_active);
                    let sample = self.vjp_jet_active_with_workspace_into(
                        u,
                        order,
                        Side::Right,
                        b,
                        &mut active,
                        ws,
                    );
                    ws.split_active = active;
                    let (_, first, g) = sample?;
                    if pass == 1 {
                        gu[i] = g;
                        continue;
                    }
                    for (dst, x) in accum[first..].iter_mut().zip(&ws.split_active) {
                        for j in 0..6 {
                            dst[j] += x[j];
                            if !dst[j].is_finite() {
                                return Err(LieError::NumericalOverflow);
                            }
                        }
                    }
                }
                if pass == 0 {
                    ctrl.copy_from_slice(&accum)
                }
            }
            Ok(())
        })();
        ws.batch_bar_se3 = accum;
        result
    }
}

impl SplitSE3Spline {
    #[allow(clippy::too_many_arguments)]
    pub fn jvp_jets_batch_with_workspace_into(
        &self,
        params: &[f64],
        order: usize,
        d: &[[f64; 6]],
        du: &[f64],
        jets: &mut [SE3Jet],
        tangents: &mut [SE3JetTangent],
        ws: &mut DiffWorkspace<'_>,
    ) -> Result<(), LieError> {
        validate_order(order)?;
        for (expected, actual) in [
            (params.len(), du.len()),
            (params.len(), jets.len()),
            (params.len(), tangents.len()),
            (self.ctrl_poses().len(), d.len()),
        ] {
            if expected != actual {
                return Err(LieError::DimensionMismatch { expected, actual });
            }
        }
        for pass in 0..2 {
            for (i, (&u, &dt)) in params.iter().zip(du).enumerate() {
                let (x, dx) = self.jvp_jet_with_workspace(u, order, Side::Right, d, dt, ws)?;
                if pass == 1 {
                    jets[i] = x;
                    tangents[i] = dx;
                }
            }
        }
        Ok(())
    }
}

impl SplitSE3Spline {
    pub fn jet_jacobian_csr(
        &self,
        params: &[f64],
        order: usize,
    ) -> Result<crate::CsrMatrix, LieError> {
        validate_order(order)?;
        let nrows = params
            .len()
            .checked_mul(6)
            .ok_or(LieError::NumericalOverflow)?;
        let ncols = self
            .ctrl_poses()
            .len()
            .checked_mul(6)
            .ok_or(LieError::NumericalOverflow)?;
        let stride = self.degree() + 1;
        let nnz = nrows
            .checked_mul(stride)
            .and_then(|x| x.checked_mul(6))
            .ok_or(LieError::NumericalOverflow)?;
        let mut csr = crate::CsrMatrix {
            nrows,
            ncols,
            indptr: vec![0],
            indices: Vec::new(),
            data: Vec::new(),
        };
        csr.indices
            .try_reserve_exact(nnz)
            .map_err(|_| LieError::NumericalOverflow)?;
        csr.data
            .try_reserve_exact(nnz)
            .map_err(|_| LieError::NumericalOverflow)?;
        csr.indptr
            .try_reserve_exact(nrows)
            .map_err(|_| LieError::NumericalOverflow)?;
        let mut active = vec![[0.; 6]; stride];
        let mut ws = self.diff_workspace()?;
        for &u in params {
            for axis in 0..6 {
                let mut bar = SE3JetCotangent::default();
                [&mut bar.pose, &mut bar.vel, &mut bar.acc, &mut bar.jerk][order][axis] = 1.;
                let (_, first, _) = self.vjp_jet_active_with_workspace_into(
                    u,
                    order,
                    Side::Right,
                    &bar,
                    &mut active,
                    &mut ws,
                )?;
                csr.indices.extend(first * 6..(first + stride) * 6);
                csr.data.extend(active.iter().flatten().copied());
                csr.indptr.push(csr.data.len());
            }
        }
        Ok(csr)
    }
}
