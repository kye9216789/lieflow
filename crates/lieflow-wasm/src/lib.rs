#![forbid(unsafe_code)]

use lieflow_core::{LieError, SE3Jet, SE3Spline, SO3Jet, SO3Spline, SE3, SO3};
use wasm_bindgen::prelude::*;

fn to_js_err(err: LieError) -> JsError {
    JsError::new(&err.to_string())
}

fn checked_mul_len(count: usize, stride: usize) -> Result<usize, LieError> {
    count.checked_mul(stride).ok_or(LieError::NumericalOverflow)
}

fn try_with_capacity<T>(cap: usize) -> Result<Vec<T>, LieError> {
    let mut out = Vec::new();
    out.try_reserve_exact(cap)
        .map_err(|_| LieError::NumericalOverflow)?;
    Ok(out)
}

fn try_alloc_vec<T: Clone>(len: usize, val: T) -> Result<Vec<T>, LieError> {
    let mut out = try_with_capacity(len)?;
    out.resize(len, val);
    Ok(out)
}

fn validate_flat_stride(slice: &[f64], stride: usize) -> Result<usize, LieError> {
    if slice.len() % stride != 0 {
        return Err(LieError::DimensionMismatch {
            expected: stride,
            actual: slice.len() % stride,
        });
    }
    Ok(slice.len() / stride)
}

fn parse_so3_flat(quats: &[f64]) -> Result<Vec<SO3>, LieError> {
    let n = validate_flat_stride(quats, 4)?;
    let mut poses = try_with_capacity(n)?;
    for c in quats.chunks_exact(4) {
        poses.push(SO3::from_quaternion(c[0], c[1], c[2], c[3])?);
    }
    Ok(poses)
}

fn parse_se3_flat(poses_flat: &[f64]) -> Result<Vec<SE3>, LieError> {
    let n = validate_flat_stride(poses_flat, 7)?;
    let mut poses = try_with_capacity(n)?;
    for c in poses_flat.chunks_exact(7) {
        let rot = SO3::from_quaternion(c[0], c[1], c[2], c[3])?;
        poses.push(SE3::from_rot_trans(rot, [c[4], c[5], c[6]])?);
    }
    Ok(poses)
}

fn so3_exp_inner(omega: &[f64]) -> Result<Vec<f64>, LieError> {
    let n = validate_flat_stride(omega, 3)?;
    let mut out = try_with_capacity(checked_mul_len(n, 4)?)?;
    for c in omega.chunks_exact(3) {
        out.extend_from_slice(&SO3::exp(&[c[0], c[1], c[2]])?.quaternion());
    }
    Ok(out)
}

fn so3_log_inner(quats: &[f64]) -> Result<Vec<f64>, LieError> {
    let n = validate_flat_stride(quats, 4)?;
    let mut out = try_with_capacity(checked_mul_len(n, 3)?)?;
    for c in quats.chunks_exact(4) {
        let r = SO3::from_quaternion(c[0], c[1], c[2], c[3])?;
        out.extend_from_slice(&r.log());
    }
    Ok(out)
}

fn so3_to_matrix_inner(quats: &[f64]) -> Result<Vec<f64>, LieError> {
    let n = validate_flat_stride(quats, 4)?;
    let mut out = try_with_capacity(checked_mul_len(n, 9)?)?;
    for c in quats.chunks_exact(4) {
        let m = SO3::from_quaternion(c[0], c[1], c[2], c[3])?.to_matrix();
        for row in &m {
            out.extend_from_slice(row);
        }
    }
    Ok(out)
}

fn se3_exp_inner(xi: &[f64]) -> Result<Vec<f64>, LieError> {
    let n = validate_flat_stride(xi, 6)?;
    let mut out = try_with_capacity(checked_mul_len(n, 7)?)?;
    for c in xi.chunks_exact(6) {
        let t = SE3::exp(&[c[0], c[1], c[2], c[3], c[4], c[5]])?;
        out.extend_from_slice(&t.rotation().quaternion());
        out.extend_from_slice(&t.translation());
    }
    Ok(out)
}

fn se3_log_inner(poses: &[f64]) -> Result<Vec<f64>, LieError> {
    let n = validate_flat_stride(poses, 7)?;
    let mut out = try_with_capacity(checked_mul_len(n, 6)?)?;
    for c in poses.chunks_exact(7) {
        let r = SO3::from_quaternion(c[0], c[1], c[2], c[3])?;
        let t = SE3::from_rot_trans(r, [c[4], c[5], c[6]])?;
        out.extend_from_slice(&t.log()?);
    }
    Ok(out)
}

fn se3_to_matrix_inner(poses: &[f64]) -> Result<Vec<f64>, LieError> {
    let n = validate_flat_stride(poses, 7)?;
    let mut out = try_with_capacity(checked_mul_len(n, 16)?)?;
    for c in poses.chunks_exact(7) {
        let r = SO3::from_quaternion(c[0], c[1], c[2], c[3])?;
        let t = SE3::from_rot_trans(r, [c[4], c[5], c[6]])?;
        let m = t.to_matrix();
        for row in &m {
            out.extend_from_slice(row);
        }
    }
    Ok(out)
}

#[wasm_bindgen]
pub fn so3_exp(omega: &[f64]) -> Result<Vec<f64>, JsError> {
    so3_exp_inner(omega).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn so3_log(quats: &[f64]) -> Result<Vec<f64>, JsError> {
    so3_log_inner(quats).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn so3_to_matrix(quats: &[f64]) -> Result<Vec<f64>, JsError> {
    so3_to_matrix_inner(quats).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn se3_exp(xi: &[f64]) -> Result<Vec<f64>, JsError> {
    se3_exp_inner(xi).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn se3_log(poses: &[f64]) -> Result<Vec<f64>, JsError> {
    se3_log_inner(poses).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn se3_to_matrix(poses: &[f64]) -> Result<Vec<f64>, JsError> {
    se3_to_matrix_inner(poses).map_err(to_js_err)
}

#[wasm_bindgen(js_name = SO3Spline)]
pub struct WasmSO3Spline {
    inner: SO3Spline,
}

impl WasmSO3Spline {
    fn from_knots_inner(
        degree: usize,
        knots: &[f64],
        control_quats: &[f64],
    ) -> Result<Self, LieError> {
        let poses = parse_so3_flat(control_quats)?;
        let mut owned_knots = try_with_capacity(knots.len())?;
        owned_knots.extend_from_slice(knots);
        let inner = SO3Spline::new(degree, owned_knots, poses)?;
        Ok(Self { inner })
    }

    fn uniform_clamped_inner(degree: usize, control_quats: &[f64]) -> Result<Self, LieError> {
        let poses = parse_so3_flat(control_quats)?;
        let inner = SO3Spline::uniform_clamped(degree, poses)?;
        Ok(Self { inner })
    }

    fn uniform_open_inner(
        degree: usize,
        control_quats: &[f64],
        dt: f64,
        t0: f64,
    ) -> Result<Self, LieError> {
        let poses = parse_so3_flat(control_quats)?;
        let inner = SO3Spline::uniform_open(degree, poses, dt, t0)?;
        Ok(Self { inner })
    }

    fn eval_inner(&self, u: f64) -> Result<Vec<f64>, LieError> {
        Ok(self.inner.eval(u)?.quaternion().to_vec())
    }

    fn eval_batch_inner(&self, params: &[f64]) -> Result<Vec<f64>, LieError> {
        let mut poses = try_alloc_vec(params.len(), SO3::identity())?;
        self.inner.eval_batch_into(params, &mut poses)?;
        let mut out = try_with_capacity(checked_mul_len(params.len(), 4)?)?;
        for p in poses {
            out.extend_from_slice(&p.quaternion());
        }
        Ok(out)
    }

    fn eval_jet_inner(&self, u: f64, max_order: usize) -> Result<Vec<f64>, LieError> {
        let jet = self.inner.eval_jet(u, max_order)?;
        let mut out = try_with_capacity(13)?;
        out.extend_from_slice(&jet.pose.quaternion());
        out.extend_from_slice(&jet.vel);
        out.extend_from_slice(&jet.acc);
        out.extend_from_slice(&jet.jerk);
        Ok(out)
    }

    fn eval_jets_batch_inner(
        &self,
        params: &[f64],
        max_order: usize,
    ) -> Result<Vec<f64>, LieError> {
        let out_len = checked_mul_len(params.len(), 13)?;
        let mut jets = try_alloc_vec(
            params.len(),
            SO3Jet {
                pose: SO3::identity(),
                vel: [0.0; 3],
                acc: [0.0; 3],
                jerk: [0.0; 3],
            },
        )?;
        self.inner
            .eval_jets_batch_into(params, max_order, &mut jets)?;
        let mut out = try_with_capacity(out_len)?;
        for jet in jets {
            out.extend_from_slice(&jet.pose.quaternion());
            out.extend_from_slice(&jet.vel);
            out.extend_from_slice(&jet.acc);
            out.extend_from_slice(&jet.jerk);
        }
        Ok(out)
    }
}

#[wasm_bindgen(js_class = SO3Spline)]
impl WasmSO3Spline {
    #[wasm_bindgen(constructor)]
    pub fn new(degree: usize, knots: &[f64], control_quats: &[f64]) -> Result<Self, JsError> {
        Self::from_knots_inner(degree, knots, control_quats).map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = uniformClamped)]
    pub fn uniform_clamped(degree: usize, control_quats: &[f64]) -> Result<Self, JsError> {
        Self::uniform_clamped_inner(degree, control_quats).map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = uniformOpen)]
    pub fn uniform_open(
        degree: usize,
        control_quats: &[f64],
        dt: f64,
        t0: f64,
    ) -> Result<Self, JsError> {
        Self::uniform_open_inner(degree, control_quats, dt, t0).map_err(to_js_err)
    }

    pub fn degree(&self) -> usize {
        self.inner.degree()
    }

    #[wasm_bindgen(js_name = numControlPoses)]
    pub fn num_control_poses(&self) -> usize {
        self.inner.num_control_poses()
    }

    pub fn domain(&self) -> Vec<f64> {
        let (a, b) = self.inner.domain();
        vec![a, b]
    }

    pub fn knots(&self) -> Vec<f64> {
        self.inner.knots().to_vec()
    }

    pub fn eval(&self, u: f64) -> Result<Vec<f64>, JsError> {
        self.eval_inner(u).map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = evalBatch)]
    pub fn eval_batch(&self, params: &[f64]) -> Result<Vec<f64>, JsError> {
        self.eval_batch_inner(params).map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = evalJet)]
    pub fn eval_jet(&self, u: f64, max_order: usize) -> Result<Vec<f64>, JsError> {
        self.eval_jet_inner(u, max_order).map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = evalJetsBatch)]
    pub fn eval_jets_batch(&self, params: &[f64], max_order: usize) -> Result<Vec<f64>, JsError> {
        self.eval_jets_batch_inner(params, max_order)
            .map_err(to_js_err)
    }
}

#[wasm_bindgen(js_name = SE3Spline)]
pub struct WasmSE3Spline {
    inner: SE3Spline,
}

impl WasmSE3Spline {
    fn from_knots_inner(
        degree: usize,
        knots: &[f64],
        control_poses: &[f64],
    ) -> Result<Self, LieError> {
        let poses = parse_se3_flat(control_poses)?;
        let mut owned_knots = try_with_capacity(knots.len())?;
        owned_knots.extend_from_slice(knots);
        let inner = SE3Spline::new(degree, owned_knots, poses)?;
        Ok(Self { inner })
    }

    fn uniform_clamped_inner(degree: usize, control_poses: &[f64]) -> Result<Self, LieError> {
        let poses = parse_se3_flat(control_poses)?;
        let inner = SE3Spline::uniform_clamped(degree, poses)?;
        Ok(Self { inner })
    }

    fn uniform_open_inner(
        degree: usize,
        control_poses: &[f64],
        dt: f64,
        t0: f64,
    ) -> Result<Self, LieError> {
        let poses = parse_se3_flat(control_poses)?;
        let inner = SE3Spline::uniform_open(degree, poses, dt, t0)?;
        Ok(Self { inner })
    }

    fn eval_inner(&self, u: f64) -> Result<Vec<f64>, LieError> {
        let p = self.inner.eval(u)?;
        let mut out = try_with_capacity(7)?;
        out.extend_from_slice(&p.rotation().quaternion());
        out.extend_from_slice(&p.translation());
        Ok(out)
    }

    fn eval_batch_inner(&self, params: &[f64]) -> Result<Vec<f64>, LieError> {
        let out_len = checked_mul_len(params.len(), 7)?;
        let mut poses = try_alloc_vec(params.len(), SE3::identity())?;
        self.inner.eval_batch_into(params, &mut poses)?;
        let mut out = try_with_capacity(out_len)?;
        for p in poses {
            out.extend_from_slice(&p.rotation().quaternion());
            out.extend_from_slice(&p.translation());
        }
        Ok(out)
    }

    fn eval_jet_inner(&self, u: f64, max_order: usize) -> Result<Vec<f64>, LieError> {
        let jet = self.inner.eval_jet(u, max_order)?;
        let mut out = try_with_capacity(25)?;
        out.extend_from_slice(&jet.pose.rotation().quaternion());
        out.extend_from_slice(&jet.pose.translation());
        out.extend_from_slice(&jet.vel);
        out.extend_from_slice(&jet.acc);
        out.extend_from_slice(&jet.jerk);
        Ok(out)
    }

    fn eval_jets_batch_inner(
        &self,
        params: &[f64],
        max_order: usize,
    ) -> Result<Vec<f64>, LieError> {
        let out_len = checked_mul_len(params.len(), 25)?;
        let mut jets = try_alloc_vec(
            params.len(),
            SE3Jet {
                pose: SE3::identity(),
                vel: [0.0; 6],
                acc: [0.0; 6],
                jerk: [0.0; 6],
            },
        )?;
        self.inner
            .eval_jets_batch_into(params, max_order, &mut jets)?;
        let mut out = try_with_capacity(out_len)?;
        for jet in jets {
            out.extend_from_slice(&jet.pose.rotation().quaternion());
            out.extend_from_slice(&jet.pose.translation());
            out.extend_from_slice(&jet.vel);
            out.extend_from_slice(&jet.acc);
            out.extend_from_slice(&jet.jerk);
        }
        Ok(out)
    }
}

#[wasm_bindgen(js_class = SE3Spline)]
impl WasmSE3Spline {
    #[wasm_bindgen(constructor)]
    pub fn new(degree: usize, knots: &[f64], control_poses: &[f64]) -> Result<Self, JsError> {
        Self::from_knots_inner(degree, knots, control_poses).map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = uniformClamped)]
    pub fn uniform_clamped(degree: usize, control_poses: &[f64]) -> Result<Self, JsError> {
        Self::uniform_clamped_inner(degree, control_poses).map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = uniformOpen)]
    pub fn uniform_open(
        degree: usize,
        control_poses: &[f64],
        dt: f64,
        t0: f64,
    ) -> Result<Self, JsError> {
        Self::uniform_open_inner(degree, control_poses, dt, t0).map_err(to_js_err)
    }

    pub fn degree(&self) -> usize {
        self.inner.degree()
    }

    #[wasm_bindgen(js_name = numControlPoses)]
    pub fn num_control_poses(&self) -> usize {
        self.inner.num_control_poses()
    }

    pub fn domain(&self) -> Vec<f64> {
        let (a, b) = self.inner.domain();
        vec![a, b]
    }

    pub fn knots(&self) -> Vec<f64> {
        self.inner.knots().to_vec()
    }

    pub fn eval(&self, u: f64) -> Result<Vec<f64>, JsError> {
        self.eval_inner(u).map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = evalBatch)]
    pub fn eval_batch(&self, params: &[f64]) -> Result<Vec<f64>, JsError> {
        self.eval_batch_inner(params).map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = evalJet)]
    pub fn eval_jet(&self, u: f64, max_order: usize) -> Result<Vec<f64>, JsError> {
        self.eval_jet_inner(u, max_order).map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = evalJetsBatch)]
    pub fn eval_jets_batch(&self, params: &[f64], max_order: usize) -> Result<Vec<f64>, JsError> {
        self.eval_jets_batch_inner(params, max_order)
            .map_err(to_js_err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOL: f64 = 16.0 * f64::EPSILON;

    fn assert_close_slice(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() <= TOL,
                "mismatch at index {i}: actual={a}, expected={e}, diff={}",
                (a - e).abs()
            );
        }
    }

    #[test]
    fn wasm_so3_primitives_match_core() {
        let omegas = [0.1, -0.2, 0.3, -0.4, 0.5, 0.25];
        let quats = so3_exp_inner(&omegas).unwrap();
        let expected_q0 = SO3::exp(&[0.1, -0.2, 0.3]).unwrap().quaternion();
        let expected_q1 = SO3::exp(&[-0.4, 0.5, 0.25]).unwrap().quaternion();
        assert_close_slice(&quats[0..4], &expected_q0);
        assert_close_slice(&quats[4..8], &expected_q1);

        let logs = so3_log_inner(&quats).unwrap();
        assert_close_slice(&logs, &omegas);

        let mats = so3_to_matrix_inner(&quats).unwrap();
        let m0 = SO3::exp(&[0.1, -0.2, 0.3]).unwrap().to_matrix();
        let m1 = SO3::exp(&[-0.4, 0.5, 0.25]).unwrap().to_matrix();
        let mut expected_mats = Vec::with_capacity(18);
        for row in m0.iter().chain(m1.iter()) {
            expected_mats.extend_from_slice(row);
        }
        assert_close_slice(&mats, &expected_mats);

        assert!(so3_exp_inner(&[0.1, 0.2]).is_err());
        assert!(so3_log_inner(&[0.0, 0.0, 0.0, 0.0]).is_err());
    }

    #[test]
    fn wasm_se3_primitives_match_core() {
        let xis = [
            0.3, -0.5, 0.7, 0.15, -0.25, 0.35, -1.0, 0.4, 0.2, -0.3, 0.1, 0.45,
        ];
        let poses = se3_exp_inner(&xis).unwrap();
        let t0 = SE3::exp(&[0.3, -0.5, 0.7, 0.15, -0.25, 0.35]).unwrap();
        let t1 = SE3::exp(&[-1.0, 0.4, 0.2, -0.3, 0.1, 0.45]).unwrap();
        assert_close_slice(&poses[0..4], &t0.rotation().quaternion());
        assert_close_slice(&poses[4..7], &t0.translation());
        assert_close_slice(&poses[7..11], &t1.rotation().quaternion());
        assert_close_slice(&poses[11..14], &t1.translation());

        let logs = se3_log_inner(&poses).unwrap();
        assert_close_slice(&logs, &xis);

        let mats = se3_to_matrix_inner(&poses).unwrap();
        let mut expected_mats = Vec::with_capacity(32);
        for row in t0.to_matrix().iter().chain(t1.to_matrix().iter()) {
            expected_mats.extend_from_slice(row);
        }
        assert_close_slice(&mats, &expected_mats);

        assert!(se3_exp_inner(&[0.1, 0.2, 0.3]).is_err());
    }

    #[test]
    fn wasm_so3_spline_matches_core() {
        let omegas = [
            [0.0, 0.0, 0.0],
            [0.2, -0.1, 0.3],
            [0.5, 0.2, -0.2],
            [0.1, 0.6, 0.1],
            [-0.2, 0.4, 0.5],
            [0.3, -0.3, 0.7],
        ];
        let poses: Vec<SO3> = omegas.iter().map(|w| SO3::exp(w).unwrap()).collect();
        let mut flat = Vec::with_capacity(poses.len() * 4);
        for p in &poses {
            flat.extend_from_slice(&p.quaternion());
        }

        let core_clamped = SO3Spline::uniform_clamped(3, poses.clone()).unwrap();
        let wasm_clamped = WasmSO3Spline::uniform_clamped_inner(3, &flat).unwrap();
        assert_eq!(wasm_clamped.degree(), core_clamped.degree());
        assert_eq!(
            wasm_clamped.num_control_poses(),
            core_clamped.num_control_poses()
        );
        assert_close_slice(&wasm_clamped.knots(), core_clamped.knots());
        assert_close_slice(
            &wasm_clamped.domain(),
            &[core_clamped.domain().0, core_clamped.domain().1],
        );

        let params = [0.0, 0.17, 0.52, 0.88, 1.0];
        let batch_poses = wasm_clamped.eval_batch_inner(&params).unwrap();
        let batch_jets = wasm_clamped.eval_jets_batch_inner(&params, 3).unwrap();
        for (i, &u) in params.iter().enumerate() {
            let core_jet = core_clamped.eval_jet(u, 3).unwrap();
            let single_pose = wasm_clamped.eval_inner(u).unwrap();
            let single_jet = wasm_clamped.eval_jet_inner(u, 3).unwrap();

            assert_close_slice(&single_pose, &core_jet.pose.quaternion());
            assert_close_slice(
                &batch_poses[i * 4..(i + 1) * 4],
                &core_jet.pose.quaternion(),
            );

            let mut expected_jet = Vec::with_capacity(13);
            expected_jet.extend_from_slice(&core_jet.pose.quaternion());
            expected_jet.extend_from_slice(&core_jet.vel);
            expected_jet.extend_from_slice(&core_jet.acc);
            expected_jet.extend_from_slice(&core_jet.jerk);
            assert_close_slice(&single_jet, &expected_jet);
            assert_close_slice(&batch_jets[i * 13..(i + 1) * 13], &expected_jet);
        }

        let core_open = SO3Spline::uniform_open(3, poses, 0.5, 1.0).unwrap();
        let wasm_open = WasmSO3Spline::uniform_open_inner(3, &flat, 0.5, 1.0).unwrap();
        let wasm_custom = WasmSO3Spline::from_knots_inner(3, core_open.knots(), &flat).unwrap();
        let u = 1.65;
        let core_j = core_open.eval_jet(u, 3).unwrap();
        let open_j = wasm_open.eval_jet_inner(u, 3).unwrap();
        let custom_j = wasm_custom.eval_jet_inner(u, 3).unwrap();
        assert_close_slice(&open_j[0..4], &core_j.pose.quaternion());
        assert_close_slice(&open_j[4..7], &core_j.vel);
        assert_close_slice(&open_j[7..10], &core_j.acc);
        assert_close_slice(&open_j[10..13], &core_j.jerk);
        assert_close_slice(&custom_j, &open_j);
    }

    #[test]
    fn wasm_se3_spline_matches_core() {
        let xis = [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.5, -0.2, 0.1, 0.15, -0.1, 0.2],
            [1.0, 0.3, -0.4, 0.3, 0.2, -0.15],
            [1.6, 0.1, 0.5, -0.1, 0.45, 0.25],
            [2.0, -0.4, 0.8, 0.2, 0.1, 0.5],
            [2.4, 0.2, 1.1, -0.25, -0.2, 0.6],
        ];
        let poses: Vec<SE3> = xis.iter().map(|x| SE3::exp(x).unwrap()).collect();
        let mut flat = Vec::with_capacity(poses.len() * 7);
        for p in &poses {
            flat.extend_from_slice(&p.rotation().quaternion());
            flat.extend_from_slice(&p.translation());
        }

        let core_clamped = SE3Spline::uniform_clamped(3, poses.clone()).unwrap();
        let wasm_clamped = WasmSE3Spline::uniform_clamped_inner(3, &flat).unwrap();
        assert_eq!(wasm_clamped.degree(), core_clamped.degree());
        assert_eq!(
            wasm_clamped.num_control_poses(),
            core_clamped.num_control_poses()
        );
        assert_close_slice(&wasm_clamped.knots(), core_clamped.knots());
        assert_close_slice(
            &wasm_clamped.domain(),
            &[core_clamped.domain().0, core_clamped.domain().1],
        );

        let params = [0.0, 0.23, 0.51, 0.79, 1.0];
        let batch_poses = wasm_clamped.eval_batch_inner(&params).unwrap();
        let batch_jets = wasm_clamped.eval_jets_batch_inner(&params, 3).unwrap();
        for (i, &u) in params.iter().enumerate() {
            let core_jet = core_clamped.eval_jet(u, 3).unwrap();
            let single_pose = wasm_clamped.eval_inner(u).unwrap();
            let single_jet = wasm_clamped.eval_jet_inner(u, 3).unwrap();

            let mut expected_pose = Vec::with_capacity(7);
            expected_pose.extend_from_slice(&core_jet.pose.rotation().quaternion());
            expected_pose.extend_from_slice(&core_jet.pose.translation());
            assert_close_slice(&single_pose, &expected_pose);
            assert_close_slice(&batch_poses[i * 7..(i + 1) * 7], &expected_pose);

            let mut expected_jet = Vec::with_capacity(25);
            expected_jet.extend_from_slice(&expected_pose);
            expected_jet.extend_from_slice(&core_jet.vel);
            expected_jet.extend_from_slice(&core_jet.acc);
            expected_jet.extend_from_slice(&core_jet.jerk);
            assert_close_slice(&single_jet, &expected_jet);
            assert_close_slice(&batch_jets[i * 25..(i + 1) * 25], &expected_jet);
        }

        let core_open = SE3Spline::uniform_open(3, poses, 0.25, -0.5).unwrap();
        let wasm_open = WasmSE3Spline::uniform_open_inner(3, &flat, 0.25, -0.5).unwrap();
        let wasm_custom = WasmSE3Spline::from_knots_inner(3, core_open.knots(), &flat).unwrap();
        let u = -0.1;
        let core_j = core_open.eval_jet(u, 3).unwrap();
        let open_j = wasm_open.eval_jet_inner(u, 3).unwrap();
        let custom_j = wasm_custom.eval_jet_inner(u, 3).unwrap();
        assert_close_slice(&open_j[0..4], &core_j.pose.rotation().quaternion());
        assert_close_slice(&open_j[4..7], &core_j.pose.translation());
        assert_close_slice(&open_j[7..13], &core_j.vel);
        assert_close_slice(&open_j[13..19], &core_j.acc);
        assert_close_slice(&open_j[19..25], &core_j.jerk);
        assert_close_slice(&custom_j, &open_j);
    }

    #[test]
    fn wasm_fallible_batch_allocation_errors_cleanly() {
        assert_eq!(
            checked_mul_len(usize::MAX / 2, 25),
            Err(LieError::NumericalOverflow)
        );
        assert_eq!(
            try_with_capacity::<f64>(usize::MAX / 4),
            Err(LieError::NumericalOverflow)
        );
        let dummy_jet = SE3Jet {
            pose: SE3::identity(),
            vel: [0.0; 6],
            acc: [0.0; 6],
            jerk: [0.0; 6],
        };
        assert_eq!(
            try_alloc_vec(usize::MAX / 8, dummy_jet),
            Err(LieError::NumericalOverflow)
        );
    }
}

#[wasm_bindgen]
pub fn uniform_clamped_knots(degree: usize, num_ctrl: usize) -> Result<Vec<f64>, JsError> {
    uniform_clamped_knots_range(degree, num_ctrl, 0., 1.)
}
#[wasm_bindgen]
pub fn uniform_clamped_knots_range(
    degree: usize,
    num_ctrl: usize,
    t0: f64,
    t1: f64,
) -> Result<Vec<f64>, JsError> {
    lieflow_core::uniform_clamped_knots_range(degree, num_ctrl, t0, t1).map_err(to_js_err)
}
