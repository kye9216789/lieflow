#![cfg(feature = "diff")]

use std::f64::consts::PI;

#[cfg(feature = "linalg")]
use lieflow_core::csr_to_faer_csc;
use lieflow_core::{
    CsrMatrix, SE3JetCotangent, SE3JetTangent, SE3Spline, SO3JetCotangent, SO3JetTangent,
    SO3Spline, Side, SE3, SO3,
};

const EPS: f64 = f64::EPSILON;
const OPTIMAL_STEP: f64 = 6.055_454_452_393_343e-6;
const COARSE_STEP: f64 = 1.0e-3;
const MID_STEP: f64 = 1.0e-4;
const MIN_CONV_CHECKS: usize = 6;

struct Rng64(u64);

impl Rng64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        lo + (hi - lo) * u
    }

    fn vec3(&mut self, bound: f64) -> [f64; 3] {
        [
            self.uniform(-bound, bound),
            self.uniform(-bound, bound),
            self.uniform(-bound, bound),
        ]
    }

    fn vec6(&mut self, bound: f64) -> [f64; 6] {
        [
            self.uniform(-bound, bound),
            self.uniform(-bound, bound),
            self.uniform(-bound, bound),
            self.uniform(-bound, bound),
            self.uniform(-bound, bound),
            self.uniform(-bound, bound),
        ]
    }

    fn unit3(&mut self) -> [f64; 3] {
        loop {
            let v = self.vec3(1.0);
            let n = vec_norm(&v);
            if n > 1e-6 {
                return [v[0] / n, v[1] / n, v[2] / n];
            }
        }
    }

    fn so3_poses(&mut self, count: usize, angle_lo: f64, angle_hi: f64) -> Vec<SO3> {
        let mut poses = Vec::with_capacity(count);
        let mut cur = SO3::exp(&self.vec3(0.7)).unwrap();
        poses.push(cur);
        for _ in 1..count {
            let axis = self.unit3();
            let angle = self.uniform(angle_lo, angle_hi);
            let step = SO3::exp(&[axis[0] * angle, axis[1] * angle, axis[2] * angle]).unwrap();
            cur = cur.compose(&step);
            poses.push(cur);
        }
        poses
    }

    fn se3_poses(&mut self, count: usize, angle_lo: f64, angle_hi: f64) -> Vec<SE3> {
        let rots = self.so3_poses(count, angle_lo, angle_hi);
        let mut poses = Vec::with_capacity(count);
        let mut pos = self.vec3(0.8);
        for r in rots {
            poses.push(SE3::from_rot_trans(r, pos).unwrap());
            let step = self.vec3(0.9);
            pos = [pos[0] + step[0], pos[1] + step[1], pos[2] + step[2]];
        }
        poses
    }
}

fn vec_dot<const N: usize>(a: &[f64; N], b: &[f64; N]) -> f64 {
    let mut s = 0.0;
    for i in 0..N {
        s += a[i] * b[i];
    }
    s
}

fn vec_norm<const N: usize>(v: &[f64; N]) -> f64 {
    vec_dot(v, v).sqrt()
}

fn vec_diff_norm<const N: usize>(a: &[f64; N], b: &[f64; N]) -> f64 {
    let mut s = 0.0;
    for i in 0..N {
        let d = a[i] - b[i];
        s += d * d;
    }
    s.sqrt()
}

fn mat_mul_vec<const N: usize>(m: &[[f64; N]; N], v: &[f64; N]) -> [f64; N] {
    let mut out = [0.0; N];
    for (row, dst) in m.iter().zip(out.iter_mut()) {
        let mut s = 0.0;
        for (&mij, &vj) in row.iter().zip(v.iter()) {
            s += mij * vj;
        }
        *dst = s;
    }
    out
}

fn make_nonuniform_knots(degree: usize, num_ctrlpts: usize) -> Vec<f64> {
    let num_interior = num_ctrlpts - degree - 1;
    let mut knots = vec![0.0; degree + 1];
    let mut cur = 0.0;
    for k in 0..num_interior {
        let inc = if k % 3 == 1 && degree >= 2 {
            0.0
        } else {
            0.19 + 0.08 * ((k % 4) as f64)
        };
        cur += inc;
        if cur == 0.0 {
            cur = 0.23;
        }
        knots.push(cur);
    }
    let end = cur + 0.31;
    knots.extend(std::iter::repeat_n(end, degree + 1));
    knots
}

fn interior_sample_points(
    knots: &[f64],
    degree: usize,
    num_ctrlpts: usize,
) -> Vec<(f64, f64, f64)> {
    let mut pts = Vec::new();
    for s in degree..num_ctrlpts {
        let a = knots[s];
        let b = knots[s + 1];
        if b - a > 1e-2 {
            pts.push((a + 0.37 * (b - a), a, b));
            pts.push((a + 0.68 * (b - a), a, b));
        }
    }
    pts
}

fn so3_tan_dot_cot(t: &SO3JetTangent, c: &SO3JetCotangent, max_order: usize) -> f64 {
    let mut s = vec_dot(&t.pose, &c.pose);
    if max_order >= 1 {
        s += vec_dot(&t.vel, &c.vel);
    }
    if max_order >= 2 {
        s += vec_dot(&t.acc, &c.acc);
    }
    if max_order >= 3 {
        s += vec_dot(&t.jerk, &c.jerk);
    }
    s
}

fn se3_tan_dot_cot(t: &SE3JetTangent, c: &SE3JetCotangent, max_order: usize) -> f64 {
    let mut s = vec_dot(&t.pose, &c.pose);
    if max_order >= 1 {
        s += vec_dot(&t.vel, &c.vel);
    }
    if max_order >= 2 {
        s += vec_dot(&t.acc, &c.acc);
    }
    if max_order >= 3 {
        s += vec_dot(&t.jerk, &c.jerk);
    }
    s
}

fn csr_matvec(csr: &CsrMatrix, x: &[f64]) -> Vec<f64> {
    assert_eq!(x.len(), csr.ncols);
    let mut y = vec![0.0; csr.nrows];
    for (row, dst) in y.iter_mut().enumerate() {
        let start = csr.indptr[row];
        let end = csr.indptr[row + 1];
        let mut s = 0.0;
        for idx in start..end {
            s += csr.data[idx] * x[csr.indices[idx]];
        }
        *dst = s;
    }
    y
}

fn csr_rmatvec(csr: &CsrMatrix, y: &[f64]) -> Vec<f64> {
    assert_eq!(y.len(), csr.nrows);
    let mut x = vec![0.0; csr.ncols];
    for (row, &yr) in y.iter().enumerate() {
        let start = csr.indptr[row];
        let end = csr.indptr[row + 1];
        for idx in start..end {
            x[csr.indices[idx]] += csr.data[idx] * yr;
        }
    }
    x
}

fn verify_adjoint_so3(tag: &str, sp: &SO3Spline, rng: &mut Rng64, max_rel_err: &mut f64) {
    let count = sp.num_control_poses();
    let p = sp.degree();
    let mut ws = sp.diff_workspace().unwrap();
    let mut bar_active = vec![[0.0; 3]; p + 1];
    let d_ctrl: Vec<[f64; 3]> = (0..count).map(|_| rng.vec3(0.8)).collect();
    let d_u = rng.uniform(-0.9, 0.9);
    let (u_min, u_max) = sp.domain();
    let mut sample_u: Vec<f64> = interior_sample_points(sp.knots(), p, count)
        .into_iter()
        .take(4)
        .map(|(u, _, _)| u)
        .collect();
    sample_u.push(u_min);
    sample_u.push(u_max);

    for &u in &sample_u {
        for &side in &[Side::Right, Side::Left] {
            for max_order in 0..=3 {
                let cot = SO3JetCotangent {
                    pose: rng.vec3(0.9),
                    vel: rng.vec3(0.9),
                    acc: rng.vec3(0.9),
                    jerk: rng.vec3(0.9),
                };
                let (jet_f, tan) = sp
                    .jvp_jet_with_workspace(u, max_order, side, &d_ctrl, d_u, &mut ws)
                    .unwrap();
                let (jet_r, first, bar_u) = sp
                    .vjp_jet_active_with_workspace_into(
                        u,
                        max_order,
                        side,
                        &cot,
                        &mut bar_active,
                        &mut ws,
                    )
                    .unwrap();
                assert_eq!(jet_f, jet_r, "{tag} SO3 jet mismatch");

                let lhs = so3_tan_dot_cot(&tan, &cot, max_order);
                let mut lhs_norm = vec_norm(&tan.pose) * vec_norm(&cot.pose);
                if max_order >= 1 {
                    lhs_norm += vec_norm(&tan.vel) * vec_norm(&cot.vel);
                }
                if max_order >= 2 {
                    lhs_norm += vec_norm(&tan.acc) * vec_norm(&cot.acc);
                }
                if max_order >= 3 {
                    lhs_norm += vec_norm(&tan.jerk) * vec_norm(&cot.jerk);
                }
                let mut rhs = d_u * bar_u;
                let mut rhs_norm = (d_u * bar_u).abs();
                for (k, b) in bar_active.iter().enumerate() {
                    rhs += vec_dot(&d_ctrl[first + k], b);
                    rhs_norm += vec_norm(&d_ctrl[first + k]) * vec_norm(b);
                }
                let scale = 1.0 + lhs_norm + rhs_norm;
                let rel = (lhs - rhs).abs() / scale;
                *max_rel_err = max_rel_err.max(rel);
                assert!(
                    rel <= 64.0 * EPS,
                    "{tag} SO3 adjoint mismatch (order={max_order}, u={u}, side={side:?}): rel={rel:e}"
                );
            }
        }
    }

    let params: Vec<f64> = interior_sample_points(sp.knots(), p, count)
        .into_iter()
        .map(|(u, _, _)| u)
        .collect();
    let cots: Vec<SO3JetCotangent> = (0..params.len())
        .map(|_| SO3JetCotangent {
            pose: rng.vec3(0.7),
            vel: rng.vec3(0.7),
            acc: rng.vec3(0.7),
            jerk: rng.vec3(0.7),
        })
        .collect();
    let d_params: Vec<f64> = (0..params.len()).map(|_| rng.uniform(-0.8, 0.8)).collect();
    let mut bar_ctrl = vec![[0.0; 3]; count];
    let mut bar_params = vec![0.0; params.len()];
    sp.vjp_jets_batch_with_workspace_into(
        &params,
        3,
        &cots,
        &mut bar_ctrl,
        &mut bar_params,
        &mut ws,
    )
    .unwrap();

    let mut lhs_batch = 0.0;
    let mut lhs_batch_norm = 0.0;
    for ((&u, cot), &du_i) in params.iter().zip(cots.iter()).zip(d_params.iter()) {
        let (_, tan) = sp.jvp_jet(u, 3, &d_ctrl, du_i).unwrap();
        lhs_batch += so3_tan_dot_cot(&tan, cot, 3);
        lhs_batch_norm += vec_norm(&tan.pose) * vec_norm(&cot.pose)
            + vec_norm(&tan.vel) * vec_norm(&cot.vel)
            + vec_norm(&tan.acc) * vec_norm(&cot.acc)
            + vec_norm(&tan.jerk) * vec_norm(&cot.jerk);
    }
    let rhs_batch: f64 = d_ctrl
        .iter()
        .zip(bar_ctrl.iter())
        .map(|(a, b)| vec_dot(a, b))
        .sum::<f64>()
        + d_params
            .iter()
            .zip(bar_params.iter())
            .map(|(a, b)| a * b)
            .sum::<f64>();
    let rhs_batch_norm: f64 = d_ctrl
        .iter()
        .zip(bar_ctrl.iter())
        .map(|(a, b)| vec_norm(a) * vec_norm(b))
        .sum::<f64>()
        + d_params
            .iter()
            .zip(bar_params.iter())
            .map(|(a, b)| (a * b).abs())
            .sum::<f64>();
    let scale_b = 1.0 + lhs_batch_norm + rhs_batch_norm;
    let rel_b = (lhs_batch - rhs_batch).abs() / scale_b;
    *max_rel_err = max_rel_err.max(rel_b);
    assert!(rel_b <= 64.0 * EPS, "{tag} SO3 batch adjoint rel={rel_b:e}");
}

fn verify_adjoint_se3(tag: &str, sp: &SE3Spline, rng: &mut Rng64, max_rel_err: &mut f64) {
    let count = sp.num_control_poses();
    let p = sp.degree();
    let mut ws = sp.diff_workspace().unwrap();
    let mut bar_active = vec![[0.0; 6]; p + 1];
    let d_ctrl: Vec<[f64; 6]> = (0..count).map(|_| rng.vec6(0.8)).collect();
    let d_u = rng.uniform(-0.9, 0.9);
    let (u_min, u_max) = sp.domain();
    let mut sample_u: Vec<f64> = interior_sample_points(sp.knots(), p, count)
        .into_iter()
        .take(4)
        .map(|(u, _, _)| u)
        .collect();
    sample_u.push(u_min);
    sample_u.push(u_max);

    for &u in &sample_u {
        for &side in &[Side::Right, Side::Left] {
            for max_order in 0..=3 {
                let cot = SE3JetCotangent {
                    pose: rng.vec6(0.9),
                    vel: rng.vec6(0.9),
                    acc: rng.vec6(0.9),
                    jerk: rng.vec6(0.9),
                };
                let (jet_f, tan) = sp
                    .jvp_jet_with_workspace(u, max_order, side, &d_ctrl, d_u, &mut ws)
                    .unwrap();
                let (jet_r, first, bar_u) = sp
                    .vjp_jet_active_with_workspace_into(
                        u,
                        max_order,
                        side,
                        &cot,
                        &mut bar_active,
                        &mut ws,
                    )
                    .unwrap();
                assert_eq!(jet_f, jet_r, "{tag} SE3 jet mismatch");

                let lhs = se3_tan_dot_cot(&tan, &cot, max_order);
                let mut lhs_norm = vec_norm(&tan.pose) * vec_norm(&cot.pose);
                if max_order >= 1 {
                    lhs_norm += vec_norm(&tan.vel) * vec_norm(&cot.vel);
                }
                if max_order >= 2 {
                    lhs_norm += vec_norm(&tan.acc) * vec_norm(&cot.acc);
                }
                if max_order >= 3 {
                    lhs_norm += vec_norm(&tan.jerk) * vec_norm(&cot.jerk);
                }
                let mut rhs = d_u * bar_u;
                let mut rhs_norm = (d_u * bar_u).abs();
                for (k, b) in bar_active.iter().enumerate() {
                    rhs += vec_dot(&d_ctrl[first + k], b);
                    rhs_norm += vec_norm(&d_ctrl[first + k]) * vec_norm(b);
                }
                let scale = 1.0 + lhs_norm + rhs_norm;
                let rel = (lhs - rhs).abs() / scale;
                *max_rel_err = max_rel_err.max(rel);
                assert!(
                    rel <= 64.0 * EPS,
                    "{tag} SE3 adjoint mismatch (order={max_order}, u={u}, side={side:?}): rel={rel:e}"
                );
            }
        }
    }

    let params: Vec<f64> = interior_sample_points(sp.knots(), p, count)
        .into_iter()
        .map(|(u, _, _)| u)
        .collect();
    let cots: Vec<SE3JetCotangent> = (0..params.len())
        .map(|_| SE3JetCotangent {
            pose: rng.vec6(0.7),
            vel: rng.vec6(0.7),
            acc: rng.vec6(0.7),
            jerk: rng.vec6(0.7),
        })
        .collect();
    let d_params: Vec<f64> = (0..params.len()).map(|_| rng.uniform(-0.8, 0.8)).collect();
    let mut bar_ctrl = vec![[0.0; 6]; count];
    let mut bar_params = vec![0.0; params.len()];
    sp.vjp_jets_batch_with_workspace_into(
        &params,
        3,
        &cots,
        &mut bar_ctrl,
        &mut bar_params,
        &mut ws,
    )
    .unwrap();

    let mut lhs_batch = 0.0;
    let mut lhs_batch_norm = 0.0;
    for ((&u, cot), &du_i) in params.iter().zip(cots.iter()).zip(d_params.iter()) {
        let (_, tan) = sp.jvp_jet(u, 3, &d_ctrl, du_i).unwrap();
        lhs_batch += se3_tan_dot_cot(&tan, cot, 3);
        lhs_batch_norm += vec_norm(&tan.pose) * vec_norm(&cot.pose)
            + vec_norm(&tan.vel) * vec_norm(&cot.vel)
            + vec_norm(&tan.acc) * vec_norm(&cot.acc)
            + vec_norm(&tan.jerk) * vec_norm(&cot.jerk);
    }
    let rhs_batch: f64 = d_ctrl
        .iter()
        .zip(bar_ctrl.iter())
        .map(|(a, b)| vec_dot(a, b))
        .sum::<f64>()
        + d_params
            .iter()
            .zip(bar_params.iter())
            .map(|(a, b)| a * b)
            .sum::<f64>();
    let rhs_batch_norm: f64 = d_ctrl
        .iter()
        .zip(bar_ctrl.iter())
        .map(|(a, b)| vec_norm(a) * vec_norm(b))
        .sum::<f64>()
        + d_params
            .iter()
            .zip(bar_params.iter())
            .map(|(a, b)| (a * b).abs())
            .sum::<f64>();
    let scale_b = 1.0 + lhs_batch_norm + rhs_batch_norm;
    let rel_b = (lhs_batch - rhs_batch).abs() / scale_b;
    *max_rel_err = max_rel_err.max(rel_b);
    assert!(rel_b <= 64.0 * EPS, "{tag} SE3 batch adjoint rel={rel_b:e}");
}

#[test]
fn adjoint_inner_product_so3_and_se3_full_matrix() {
    let mut rng = Rng64(0xA010_0001);
    let mut max_rel_err = 0.0_f64;

    for degree in 1..=5 {
        let count = degree + 6;
        let sp_r_clamped =
            SO3Spline::uniform_clamped(degree, rng.so3_poses(count, 0.05, 1.8)).unwrap();
        let sp_r_open =
            SO3Spline::uniform_open(degree, rng.so3_poses(count, 0.05, 1.8), 0.35, -1.2).unwrap();
        let sp_r_nonunif = SO3Spline::new(
            degree,
            make_nonuniform_knots(degree, count),
            rng.so3_poses(count, 0.05, 1.8),
        )
        .unwrap();
        verify_adjoint_so3(
            &format!("clamped p={degree}"),
            &sp_r_clamped,
            &mut rng,
            &mut max_rel_err,
        );
        verify_adjoint_so3(
            &format!("open p={degree}"),
            &sp_r_open,
            &mut rng,
            &mut max_rel_err,
        );
        verify_adjoint_so3(
            &format!("nonunif p={degree}"),
            &sp_r_nonunif,
            &mut rng,
            &mut max_rel_err,
        );

        let sp_t_clamped =
            SE3Spline::uniform_clamped(degree, rng.se3_poses(count, 0.05, 1.8)).unwrap();
        let sp_t_open =
            SE3Spline::uniform_open(degree, rng.se3_poses(count, 0.05, 1.8), 0.35, -1.2).unwrap();
        let sp_t_nonunif = SE3Spline::new(
            degree,
            make_nonuniform_knots(degree, count),
            rng.se3_poses(count, 0.05, 1.8),
        )
        .unwrap();
        verify_adjoint_se3(
            &format!("clamped p={degree}"),
            &sp_t_clamped,
            &mut rng,
            &mut max_rel_err,
        );
        verify_adjoint_se3(
            &format!("open p={degree}"),
            &sp_t_open,
            &mut rng,
            &mut max_rel_err,
        );
        verify_adjoint_se3(
            &format!("nonunif p={degree}"),
            &sp_t_nonunif,
            &mut rng,
            &mut max_rel_err,
        );
    }

    for &(tag, lo, hi) in &[
        ("small-angle", 1e-9, 1e-6),
        ("near-pi", PI - 1e-2, PI - 1e-4),
    ] {
        let count = 9;
        let sp_r = SO3Spline::uniform_clamped(3, rng.so3_poses(count, lo, hi)).unwrap();
        let sp_t = SE3Spline::uniform_clamped(3, rng.se3_poses(count, lo, hi)).unwrap();
        verify_adjoint_so3(tag, &sp_r, &mut rng, &mut max_rel_err);
        verify_adjoint_se3(tag, &sp_t, &mut rng, &mut max_rel_err);
    }

    let hi_deg = 18;
    let hi_count = hi_deg + 4;
    let sp_r_hi = SO3Spline::uniform_clamped(hi_deg, rng.so3_poses(hi_count, 0.05, 0.6)).unwrap();
    let sp_t_hi = SE3Spline::uniform_clamped(hi_deg, rng.se3_poses(hi_count, 0.05, 0.6)).unwrap();
    verify_adjoint_so3("high p=18", &sp_r_hi, &mut rng, &mut max_rel_err);
    verify_adjoint_se3("high p=18", &sp_t_hi, &mut rng, &mut max_rel_err);

    println!(
        "diff_harness adjoint max_rel_err={max_rel_err:e} ({:.2} EPS)",
        max_rel_err / EPS
    );
    assert!(max_rel_err <= 64.0 * EPS);
}

#[derive(Default)]
struct DiffConvCounts {
    ctrl: [usize; 4],
    param: [usize; 4],
}

#[allow(clippy::too_many_arguments)]
fn check_fd_oh2<const N: usize, F>(
    label: &str,
    analytic: &[f64; N],
    f_scale: f64,
    char_len: f64,
    coarse_mult: f64,
    mid_mult: f64,
    tol_factor: f64,
    fd_at: F,
    conv_count: &mut usize,
) where
    F: Fn(f64) -> [f64; N],
{
    let h_opt = OPTIMAL_STEP * char_len;
    let h_coarse = coarse_mult * char_len;
    let h_mid = mid_mult * char_len;

    let scale = 1.0 + vec_norm(analytic) + f_scale;
    let fd_opt = fd_at(h_opt);
    let err_opt = vec_diff_norm(analytic, &fd_opt);
    assert!(
        err_opt <= tol_factor * scale,
        "{label}: err_opt={err_opt:e} exceeds {} (scale={scale:e})",
        tol_factor * scale
    );

    let e_coarse = vec_diff_norm(analytic, &fd_at(h_coarse));
    let e_mid = vec_diff_norm(analytic, &fd_at(h_mid));
    if e_mid > 1e-10 * scale {
        let ratio = e_coarse / e_mid;
        assert!(
            (50.0..=200.0).contains(&ratio),
            "{label}: O(h^2) ratio={ratio} (e_coarse={e_coarse:e}, e_mid={e_mid:e})"
        );
        *conv_count += 1;
    }
}

fn verify_fd_so3_spline(
    tag: &str,
    sp: &SO3Spline,
    rng: &mut Rng64,
    counts: &mut DiffConvCounts,
    max_samples: usize,
) {
    let p = sp.degree();
    let count = sp.num_control_poses();
    let mut ws = sp.diff_workspace().unwrap();
    let mut jac_blocks = vec![[[0.0; 3]; 3]; p + 1];
    let mut bar_active = vec![[0.0; 3]; p + 1];

    let d_ctrl: Vec<[f64; 3]> = (0..count).map(|_| rng.vec3(0.4)).collect();
    let zero_ctrl = vec![[0.0; 3]; count];
    let samples = interior_sample_points(sp.knots(), p, count);

    for &(u, lo, hi) in samples.iter().take(max_samples) {
        let (jet, tan_ctrl) = sp.jvp_jet(u, 3, &d_ctrl, 0.0).unwrap();
        let (jet_u, tan_u) = sp.jvp_jet(u, 3, &zero_ctrl, 1.0).unwrap();
        assert_eq!(jet, jet_u);

        let (pose_p, first_p, d_pose_du) = sp
            .pose_jacobian_active_with_workspace_into(u, Side::Right, &mut jac_blocks, &mut ws)
            .unwrap();
        assert_eq!(pose_p, jet.pose);
        let mut from_pose_jac = [0.0; 3];
        for (k, blk) in jac_blocks.iter().enumerate() {
            let v = mat_mul_vec(blk, &d_ctrl[first_p + k]);
            for i in 0..3 {
                from_pose_jac[i] += v[i];
            }
        }
        let pose_scale = 1.0 + vec_norm(&tan_ctrl.pose);
        assert!(vec_diff_norm(&from_pose_jac, &tan_ctrl.pose) <= 64.0 * EPS * pose_scale);
        assert!(
            vec_diff_norm(&d_pose_du, &tan_u.pose) <= 64.0 * EPS * (1.0 + vec_norm(&tan_u.pose))
        );

        let tan_ctrl_arr = [tan_ctrl.pose, tan_ctrl.vel, tan_ctrl.acc, tan_ctrl.jerk];
        let tan_u_arr = [tan_u.pose, tan_u.vel, tan_u.acc, tan_u.jerk];
        let jet_scales = [
            1.0,
            vec_norm(&jet.vel),
            vec_norm(&jet.acc),
            vec_norm(&jet.jerk),
        ];

        for order in 0..=3 {
            let (_, first_o, dy_du) = sp
                .jet_jacobians_active_with_workspace_into(
                    u,
                    order,
                    Side::Right,
                    &mut jac_blocks,
                    &mut ws,
                )
                .unwrap();
            assert_eq!(first_o, first_p);
            let mut from_jac = [0.0; 3];
            for (k, blk) in jac_blocks.iter().enumerate() {
                let v = mat_mul_vec(blk, &d_ctrl[first_o + k]);
                for i in 0..3 {
                    from_jac[i] += v[i];
                }
            }
            let sc = 1.0 + vec_norm(&tan_ctrl_arr[order]);
            assert!(vec_diff_norm(&from_jac, &tan_ctrl_arr[order]) <= 64.0 * EPS * sc);
            assert!(
                vec_diff_norm(&dy_du, &tan_u_arr[order])
                    <= 64.0 * EPS * (1.0 + vec_norm(&tan_u_arr[order]))
            );
        }

        let cot = SO3JetCotangent {
            pose: rng.vec3(0.6),
            vel: rng.vec3(0.6),
            acc: rng.vec3(0.6),
            jerk: rng.vec3(0.6),
        };
        let (_, first_v, bar_u) = sp
            .vjp_jet_active_with_workspace_into(u, 3, Side::Right, &cot, &mut bar_active, &mut ws)
            .unwrap();
        let vjp_ctrl_dot: f64 = bar_active
            .iter()
            .enumerate()
            .map(|(k, b)| vec_dot(&d_ctrl[first_v + k], b))
            .sum();
        let jvp_ctrl_dot = so3_tan_dot_cot(&tan_ctrl, &cot, 3);
        assert!(
            (vjp_ctrl_dot - jvp_ctrl_dot).abs()
                <= 64.0 * EPS * (1.0 + vjp_ctrl_dot.abs() + jvp_ctrl_dot.abs())
        );
        let jvp_u_dot = so3_tan_dot_cot(&tan_u, &cot, 3);
        assert!((bar_u - jvp_u_dot).abs() <= 64.0 * EPS * (1.0 + bar_u.abs() + jvp_u_dot.abs()));

        let ctrl_char_len = 1.0;
        let eval_perturbed_ctrl = |h: f64| -> [[f64; 3]; 4] {
            let poses_p: Vec<SO3> = sp
                .control_poses()
                .iter()
                .zip(d_ctrl.iter())
                .map(|(r, d)| r.rplus(&[h * d[0], h * d[1], h * d[2]]).unwrap())
                .collect();
            let poses_m: Vec<SO3> = sp
                .control_poses()
                .iter()
                .zip(d_ctrl.iter())
                .map(|(r, d)| r.rplus(&[-h * d[0], -h * d[1], -h * d[2]]).unwrap())
                .collect();
            let sp_p = SO3Spline::new(p, sp.knots().to_vec(), poses_p).unwrap();
            let sp_m = SO3Spline::new(p, sp.knots().to_vec(), poses_m).unwrap();
            let jp = sp_p.eval_jet(u, 3).unwrap();
            let jm = sp_m.eval_jet(u, 3).unwrap();
            let dp = jp.pose.rminus(&jet.pose);
            let dm = jm.pose.rminus(&jet.pose);
            let inv = 1.0 / (2.0 * h);
            [
                [
                    (dp[0] - dm[0]) * inv,
                    (dp[1] - dm[1]) * inv,
                    (dp[2] - dm[2]) * inv,
                ],
                [
                    (jp.vel[0] - jm.vel[0]) * inv,
                    (jp.vel[1] - jm.vel[1]) * inv,
                    (jp.vel[2] - jm.vel[2]) * inv,
                ],
                [
                    (jp.acc[0] - jm.acc[0]) * inv,
                    (jp.acc[1] - jm.acc[1]) * inv,
                    (jp.acc[2] - jm.acc[2]) * inv,
                ],
                [
                    (jp.jerk[0] - jm.jerk[0]) * inv,
                    (jp.jerk[1] - jm.jerk[1]) * inv,
                    (jp.jerk[2] - jm.jerk[2]) * inv,
                ],
            ]
        };

        for order in 0..=3 {
            let tol = if p > 10 { 1e-7 } else { 1e-8 };
            check_fd_oh2(
                &format!("{tag} SO3 ctrl order={order}"),
                &tan_ctrl_arr[order],
                jet_scales[order],
                ctrl_char_len,
                1.0e-2,
                1.0e-3,
                tol,
                |h| eval_perturbed_ctrl(h)[order],
                &mut counts.ctrl[order],
            );
        }

        let u_char_len = (hi - lo) / (p as f64).sqrt();
        if u - lo > 2.5 * COARSE_STEP * u_char_len && hi - u > 2.5 * COARSE_STEP * u_char_len {
            for order in 0..=3 {
                let tol = if p > 10 { 1e-7 } else { 1e-8 };
                let (cm, mm) =
                    if order == 0 && u - lo > 2.5e-2 * u_char_len && hi - u > 2.5e-2 * u_char_len {
                        (1.0e-2, 1.0e-3)
                    } else {
                        (COARSE_STEP, MID_STEP)
                    };
                check_fd_oh2(
                    &format!("{tag} SO3 u order={order}"),
                    &tan_u_arr[order],
                    jet_scales[order],
                    u_char_len,
                    cm,
                    mm,
                    tol,
                    |h| {
                        let jp = sp.eval_jet(u + h, 3).unwrap();
                        let jm = sp.eval_jet(u - h, 3).unwrap();
                        let inv = 1.0 / (2.0 * h);
                        match order {
                            0 => {
                                let dp = jp.pose.rminus(&jet.pose);
                                let dm = jm.pose.rminus(&jet.pose);
                                [
                                    (dp[0] - dm[0]) * inv,
                                    (dp[1] - dm[1]) * inv,
                                    (dp[2] - dm[2]) * inv,
                                ]
                            }
                            1 => [
                                (jp.vel[0] - jm.vel[0]) * inv,
                                (jp.vel[1] - jm.vel[1]) * inv,
                                (jp.vel[2] - jm.vel[2]) * inv,
                            ],
                            2 => [
                                (jp.acc[0] - jm.acc[0]) * inv,
                                (jp.acc[1] - jm.acc[1]) * inv,
                                (jp.acc[2] - jm.acc[2]) * inv,
                            ],
                            3 => [
                                (jp.jerk[0] - jm.jerk[0]) * inv,
                                (jp.jerk[1] - jm.jerk[1]) * inv,
                                (jp.jerk[2] - jm.jerk[2]) * inv,
                            ],
                            _ => unreachable!(),
                        }
                    },
                    &mut counts.param[order],
                );
            }
        }
    }
}

fn verify_fd_se3_spline(
    tag: &str,
    sp: &SE3Spline,
    rng: &mut Rng64,
    counts: &mut DiffConvCounts,
    max_samples: usize,
) {
    let p = sp.degree();
    let count = sp.num_control_poses();
    let mut ws = sp.diff_workspace().unwrap();
    let mut jac_blocks = vec![[[0.0; 6]; 6]; p + 1];
    let mut bar_active = vec![[0.0; 6]; p + 1];

    let d_ctrl: Vec<[f64; 6]> = (0..count).map(|_| rng.vec6(0.4)).collect();
    let zero_ctrl = vec![[0.0; 6]; count];
    let samples = interior_sample_points(sp.knots(), p, count);

    for &(u, lo, hi) in samples.iter().take(max_samples) {
        let (jet, tan_ctrl) = sp.jvp_jet(u, 3, &d_ctrl, 0.0).unwrap();
        let (jet_u, tan_u) = sp.jvp_jet(u, 3, &zero_ctrl, 1.0).unwrap();
        assert_eq!(jet, jet_u);

        let (pose_p, first_p, d_pose_du) = sp
            .pose_jacobian_active_with_workspace_into(u, Side::Right, &mut jac_blocks, &mut ws)
            .unwrap();
        assert_eq!(pose_p, jet.pose);
        let mut from_pose_jac = [0.0; 6];
        for (k, blk) in jac_blocks.iter().enumerate() {
            let v = mat_mul_vec(blk, &d_ctrl[first_p + k]);
            for i in 0..6 {
                from_pose_jac[i] += v[i];
            }
        }
        let pose_scale = 1.0 + vec_norm(&tan_ctrl.pose);
        assert!(vec_diff_norm(&from_pose_jac, &tan_ctrl.pose) <= 64.0 * EPS * pose_scale);
        assert!(
            vec_diff_norm(&d_pose_du, &tan_u.pose) <= 64.0 * EPS * (1.0 + vec_norm(&tan_u.pose))
        );

        let tan_ctrl_arr = [tan_ctrl.pose, tan_ctrl.vel, tan_ctrl.acc, tan_ctrl.jerk];
        let tan_u_arr = [tan_u.pose, tan_u.vel, tan_u.acc, tan_u.jerk];
        let jet_scales = [
            1.0,
            vec_norm(&jet.vel),
            vec_norm(&jet.acc),
            vec_norm(&jet.jerk),
        ];

        for order in 0..=3 {
            let (_, first_o, dy_du) = sp
                .jet_jacobians_active_with_workspace_into(
                    u,
                    order,
                    Side::Right,
                    &mut jac_blocks,
                    &mut ws,
                )
                .unwrap();
            assert_eq!(first_o, first_p);
            let mut from_jac = [0.0; 6];
            for (k, blk) in jac_blocks.iter().enumerate() {
                let v = mat_mul_vec(blk, &d_ctrl[first_o + k]);
                for i in 0..6 {
                    from_jac[i] += v[i];
                }
            }
            let sc = 1.0 + vec_norm(&tan_ctrl_arr[order]);
            assert!(vec_diff_norm(&from_jac, &tan_ctrl_arr[order]) <= 64.0 * EPS * sc);
            assert!(
                vec_diff_norm(&dy_du, &tan_u_arr[order])
                    <= 64.0 * EPS * (1.0 + vec_norm(&tan_u_arr[order]))
            );
        }

        let cot = SE3JetCotangent {
            pose: rng.vec6(0.6),
            vel: rng.vec6(0.6),
            acc: rng.vec6(0.6),
            jerk: rng.vec6(0.6),
        };
        let (_, first_v, bar_u) = sp
            .vjp_jet_active_with_workspace_into(u, 3, Side::Right, &cot, &mut bar_active, &mut ws)
            .unwrap();
        let vjp_ctrl_dot: f64 = bar_active
            .iter()
            .enumerate()
            .map(|(k, b)| vec_dot(&d_ctrl[first_v + k], b))
            .sum();
        let jvp_ctrl_dot = se3_tan_dot_cot(&tan_ctrl, &cot, 3);
        assert!(
            (vjp_ctrl_dot - jvp_ctrl_dot).abs()
                <= 64.0 * EPS * (1.0 + vjp_ctrl_dot.abs() + jvp_ctrl_dot.abs())
        );
        let jvp_u_dot = se3_tan_dot_cot(&tan_u, &cot, 3);
        assert!((bar_u - jvp_u_dot).abs() <= 64.0 * EPS * (1.0 + bar_u.abs() + jvp_u_dot.abs()));

        let ctrl_char_len = 1.0;
        let eval_perturbed_ctrl = |h: f64| -> [[f64; 6]; 4] {
            let poses_p: Vec<SE3> = sp
                .control_poses()
                .iter()
                .zip(d_ctrl.iter())
                .map(|(t, d)| {
                    t.rplus(&[h * d[0], h * d[1], h * d[2], h * d[3], h * d[4], h * d[5]])
                        .unwrap()
                })
                .collect();
            let poses_m: Vec<SE3> = sp
                .control_poses()
                .iter()
                .zip(d_ctrl.iter())
                .map(|(t, d)| {
                    t.rplus(&[
                        -h * d[0],
                        -h * d[1],
                        -h * d[2],
                        -h * d[3],
                        -h * d[4],
                        -h * d[5],
                    ])
                    .unwrap()
                })
                .collect();
            let sp_p = SE3Spline::new(p, sp.knots().to_vec(), poses_p).unwrap();
            let sp_m = SE3Spline::new(p, sp.knots().to_vec(), poses_m).unwrap();
            let jp = sp_p.eval_jet(u, 3).unwrap();
            let jm = sp_m.eval_jet(u, 3).unwrap();
            let dp = jp.pose.rminus(&jet.pose).unwrap();
            let dm = jm.pose.rminus(&jet.pose).unwrap();
            let inv = 1.0 / (2.0 * h);
            let mut out = [[0.0; 6]; 4];
            for i in 0..6 {
                out[0][i] = (dp[i] - dm[i]) * inv;
                out[1][i] = (jp.vel[i] - jm.vel[i]) * inv;
                out[2][i] = (jp.acc[i] - jm.acc[i]) * inv;
                out[3][i] = (jp.jerk[i] - jm.jerk[i]) * inv;
            }
            out
        };

        for order in 0..=3 {
            let tol = if p > 10 { 1e-7 } else { 1e-8 };
            check_fd_oh2(
                &format!("{tag} SE3 ctrl order={order}"),
                &tan_ctrl_arr[order],
                jet_scales[order],
                ctrl_char_len,
                1.0e-2,
                1.0e-3,
                tol,
                |h| eval_perturbed_ctrl(h)[order],
                &mut counts.ctrl[order],
            );
        }

        let u_char_len = (hi - lo) / (p as f64).sqrt();
        if u - lo > 2.5 * COARSE_STEP * u_char_len && hi - u > 2.5 * COARSE_STEP * u_char_len {
            for order in 0..=3 {
                let tol = if p > 10 { 1e-7 } else { 1e-8 };
                let (cm, mm) =
                    if order == 0 && u - lo > 2.5e-2 * u_char_len && hi - u > 2.5e-2 * u_char_len {
                        (1.0e-2, 1.0e-3)
                    } else {
                        (COARSE_STEP, MID_STEP)
                    };
                check_fd_oh2(
                    &format!("{tag} SE3 u order={order}"),
                    &tan_u_arr[order],
                    jet_scales[order],
                    u_char_len,
                    cm,
                    mm,
                    tol,
                    |h| {
                        let jp = sp.eval_jet(u + h, 3).unwrap();
                        let jm = sp.eval_jet(u - h, 3).unwrap();
                        let inv = 1.0 / (2.0 * h);
                        let mut out = [0.0; 6];
                        match order {
                            0 => {
                                let dp = jp.pose.rminus(&jet.pose).unwrap();
                                let dm = jm.pose.rminus(&jet.pose).unwrap();
                                for (i, dst) in out.iter_mut().enumerate() {
                                    *dst = (dp[i] - dm[i]) * inv;
                                }
                            }
                            1 => {
                                for (i, dst) in out.iter_mut().enumerate() {
                                    *dst = (jp.vel[i] - jm.vel[i]) * inv;
                                }
                            }
                            2 => {
                                for (i, dst) in out.iter_mut().enumerate() {
                                    *dst = (jp.acc[i] - jm.acc[i]) * inv;
                                }
                            }
                            3 => {
                                for (i, dst) in out.iter_mut().enumerate() {
                                    *dst = (jp.jerk[i] - jm.jerk[i]) * inv;
                                }
                            }
                            _ => unreachable!(),
                        }
                        out
                    },
                    &mut counts.param[order],
                );
            }
        }
    }
}

#[test]
fn central_difference_and_oh2_convergence_so3_and_se3() {
    let mut rng = Rng64(0xFD00_0002);
    let mut so3_counts = DiffConvCounts::default();
    let mut se3_counts = DiffConvCounts::default();

    for degree in 1..=5 {
        let count = degree + 5;
        let sp_r_clamped =
            SO3Spline::uniform_clamped(degree, rng.so3_poses(count, 0.08, 1.4)).unwrap();
        let sp_r_open =
            SO3Spline::uniform_open(degree, rng.so3_poses(count, 0.08, 1.4), 0.4, -0.5).unwrap();
        let sp_r_nonunif = SO3Spline::new(
            degree,
            make_nonuniform_knots(degree, count),
            rng.so3_poses(count, 0.08, 1.4),
        )
        .unwrap();
        verify_fd_so3_spline(
            &format!("clamped p={degree}"),
            &sp_r_clamped,
            &mut rng,
            &mut so3_counts,
            4,
        );
        verify_fd_so3_spline(
            &format!("open p={degree}"),
            &sp_r_open,
            &mut rng,
            &mut so3_counts,
            4,
        );
        verify_fd_so3_spline(
            &format!("nonunif p={degree}"),
            &sp_r_nonunif,
            &mut rng,
            &mut so3_counts,
            4,
        );

        let sp_t_clamped =
            SE3Spline::uniform_clamped(degree, rng.se3_poses(count, 0.08, 1.4)).unwrap();
        let sp_t_open =
            SE3Spline::uniform_open(degree, rng.se3_poses(count, 0.08, 1.4), 0.4, -0.5).unwrap();
        let sp_t_nonunif = SE3Spline::new(
            degree,
            make_nonuniform_knots(degree, count),
            rng.se3_poses(count, 0.08, 1.4),
        )
        .unwrap();
        verify_fd_se3_spline(
            &format!("clamped p={degree}"),
            &sp_t_clamped,
            &mut rng,
            &mut se3_counts,
            4,
        );
        verify_fd_se3_spline(
            &format!("open p={degree}"),
            &sp_t_open,
            &mut rng,
            &mut se3_counts,
            4,
        );
        verify_fd_se3_spline(
            &format!("nonunif p={degree}"),
            &sp_t_nonunif,
            &mut rng,
            &mut se3_counts,
            4,
        );
    }

    let mut hi_so3_counts = DiffConvCounts::default();
    let mut hi_se3_counts = DiffConvCounts::default();
    let hi_deg = 18;
    let hi_count = hi_deg + 4;
    let sp_r_hi = SO3Spline::uniform_clamped(hi_deg, rng.so3_poses(hi_count, 0.08, 0.5)).unwrap();
    let sp_t_hi = SE3Spline::uniform_clamped(hi_deg, rng.se3_poses(hi_count, 0.08, 0.5)).unwrap();
    verify_fd_so3_spline("high p=18", &sp_r_hi, &mut rng, &mut hi_so3_counts, 4);
    verify_fd_se3_spline("high p=18", &sp_t_hi, &mut rng, &mut hi_se3_counts, 4);

    println!(
        "diff_harness conv_counts: so3_ctrl={:?} so3_param={:?} se3_ctrl={:?} se3_param={:?} hi_so3_ctrl={:?} hi_so3_param={:?} hi_se3_ctrl={:?} hi_se3_param={:?}",
        so3_counts.ctrl,
        so3_counts.param,
        se3_counts.ctrl,
        se3_counts.param,
        hi_so3_counts.ctrl,
        hi_so3_counts.param,
        hi_se3_counts.ctrl,
        hi_se3_counts.param
    );

    for order in 0..=3 {
        assert!(
            so3_counts.ctrl[order] >= MIN_CONV_CHECKS,
            "SO3 ctrl order {order} conv checks: {}",
            so3_counts.ctrl[order]
        );
        assert!(
            so3_counts.param[order] >= MIN_CONV_CHECKS,
            "SO3 param order {order} conv checks: {}",
            so3_counts.param[order]
        );
        assert!(
            se3_counts.ctrl[order] >= MIN_CONV_CHECKS,
            "SE3 ctrl order {order} conv checks: {}",
            se3_counts.ctrl[order]
        );
        assert!(
            se3_counts.param[order] >= MIN_CONV_CHECKS,
            "SE3 param order {order} conv checks: {}",
            se3_counts.param[order]
        );
        assert!(
            hi_so3_counts.ctrl[order] >= 1 && hi_so3_counts.param[order] >= 1,
            "SO3 p=18 order {order} conv checks: ctrl={}, param={}",
            hi_so3_counts.ctrl[order],
            hi_so3_counts.param[order]
        );
        assert!(
            hi_se3_counts.ctrl[order] >= 1 && hi_se3_counts.param[order] >= 1,
            "SE3 p=18 order {order} conv checks: ctrl={}, param={}",
            hi_se3_counts.ctrl[order],
            hi_se3_counts.param[order]
        );
    }
}

fn verify_csr_csc_and_faer(csr: &CsrMatrix, x: &[f64]) {
    assert_eq!(csr.indptr.len(), csr.nrows + 1);
    assert_eq!(csr.indptr[0], 0);
    assert_eq!(csr.indptr[csr.nrows], csr.data.len());
    assert_eq!(csr.indices.len(), csr.data.len());
    for row in 0..csr.nrows {
        let start = csr.indptr[row];
        let end = csr.indptr[row + 1];
        for pair in csr.indices[start..end].windows(2) {
            assert!(pair[0] < pair[1]);
        }
    }

    let mut col_ptrs = vec![0usize; csr.ncols + 1];
    let mut row_indices = vec![0usize; csr.data.len()];
    let mut values = vec![0.0_f64; csr.data.len()];
    let mut cursor = vec![0usize; csr.ncols];
    csr.write_csc_into(&mut values, &mut row_indices, &mut col_ptrs, &mut cursor)
        .unwrap();

    let y_csr = csr_matvec(csr, x);
    let mut y_csc = vec![0.0; csr.nrows];
    for col in 0..csr.ncols {
        let start = col_ptrs[col];
        let end = col_ptrs[col + 1];
        for idx in start..end {
            y_csc[row_indices[idx]] += values[idx] * x[col];
        }
    }
    for (a, b) in y_csr.iter().zip(y_csc.iter()) {
        assert!((a - b).abs() <= 64.0 * EPS * (1.0 + a.abs() + b.abs()));
    }

    #[cfg(feature = "linalg")]
    {
        let faer_mat = csr_to_faer_csc(csr).unwrap();
        assert_eq!(faer_mat.nrows(), csr.nrows);
        assert_eq!(faer_mat.ncols(), csr.ncols);
        let (sym, fvals) = faer_mat.parts();
        assert_eq!(sym.col_ptr(), &col_ptrs[..]);
        assert_eq!(sym.row_idx(), &row_indices[..]);
        assert_eq!(fvals, &values[..]);
    }
}

#[test]
fn sparse_csr_csc_and_optional_faer_verification() {
    let mut rng = Rng64(0xC5C0_0003);

    for &degree in &[1usize, 2, 3, 5, 18] {
        let count = degree + 5;
        let sp_r = SO3Spline::uniform_clamped(degree, rng.so3_poses(count, 0.06, 1.1)).unwrap();
        let sp_t = SE3Spline::uniform_clamped(degree, rng.se3_poses(count, 0.06, 1.1)).unwrap();

        let empty_r = sp_r.pose_jacobian_csr(&[]).unwrap();
        assert_eq!(empty_r.nrows, 0);
        assert_eq!(empty_r.ncols, count * 3);
        verify_csr_csc_and_faer(&empty_r, &vec![0.0; count * 3]);

        let empty_t = sp_t.pose_jacobian_csr(&[]).unwrap();
        assert_eq!(empty_t.nrows, 0);
        assert_eq!(empty_t.ncols, count * 6);
        verify_csr_csc_and_faer(&empty_t, &vec![0.0; count * 6]);

        let params: Vec<f64> = (0..7).map(|i| i as f64 / 6.0).collect();
        let d_ctrl_r: Vec<[f64; 3]> = (0..count).map(|_| rng.vec3(0.7)).collect();
        let d_ctrl_r_flat: Vec<f64> = d_ctrl_r.iter().flat_map(|v| *v).collect();
        let d_ctrl_t: Vec<[f64; 6]> = (0..count).map(|_| rng.vec6(0.7)).collect();
        let d_ctrl_t_flat: Vec<f64> = d_ctrl_t.iter().flat_map(|v| *v).collect();

        let mut ws_r = sp_r.diff_workspace().unwrap();
        let mut ws_t = sp_t.diff_workspace().unwrap();
        let mut blocks_r = vec![[[0.0; 3]; 3]; degree + 1];
        let mut blocks_t = vec![[[0.0; 6]; 6]; degree + 1];

        for order in 0..=3 {
            let csr_r = if order == 0 {
                let p_csr = sp_r.pose_jacobian_csr(&params).unwrap();
                let j_csr = sp_r.jet_jacobian_csr(&params, 0).unwrap();
                assert_eq!(p_csr, j_csr);
                p_csr
            } else {
                sp_r.jet_jacobian_csr(&params, order).unwrap()
            };
            verify_csr_csc_and_faer(&csr_r, &d_ctrl_r_flat);

            let y_r = csr_matvec(&csr_r, &d_ctrl_r_flat);
            for (m, &u) in params.iter().enumerate() {
                let (_, first, _) = sp_r
                    .jet_jacobians_active_with_workspace_into(
                        u,
                        order,
                        Side::Right,
                        &mut blocks_r,
                        &mut ws_r,
                    )
                    .unwrap();
                for row in 0..3 {
                    let g_row = m * 3 + row;
                    let start = csr_r.indptr[g_row];
                    let end = csr_r.indptr[g_row + 1];
                    assert_eq!(end - start, (degree + 1) * 3);
                    let mut idx = start;
                    for (k, blk) in blocks_r.iter().enumerate() {
                        for col in 0..3 {
                            assert_eq!(csr_r.indices[idx], (first + k) * 3 + col);
                            assert!((csr_r.data[idx] - blk[row][col]).abs() <= 16.0 * EPS);
                            idx += 1;
                        }
                    }
                }
                let (_, tan) = sp_r.jvp_jet(u, order, &d_ctrl_r, 0.0).unwrap();
                let expected = match order {
                    0 => tan.pose,
                    1 => tan.vel,
                    2 => tan.acc,
                    3 => tan.jerk,
                    _ => unreachable!(),
                };
                let got = [y_r[m * 3], y_r[m * 3 + 1], y_r[m * 3 + 2]];
                let sc = 1.0 + vec_norm(&expected);
                assert!(vec_diff_norm(&got, &expected) <= 64.0 * EPS * sc);
            }

            let bar_y_r: Vec<f64> = (0..params.len() * 3)
                .map(|_| rng.uniform(-0.8, 0.8))
                .collect();
            let cots_r: Vec<SO3JetCotangent> = (0..params.len())
                .map(|m| {
                    let v = [bar_y_r[m * 3], bar_y_r[m * 3 + 1], bar_y_r[m * 3 + 2]];
                    let mut c = SO3JetCotangent::default();
                    match order {
                        0 => c.pose = v,
                        1 => c.vel = v,
                        2 => c.acc = v,
                        3 => c.jerk = v,
                        _ => unreachable!(),
                    }
                    c
                })
                .collect();
            let mut vjp_ctrl_r = vec![[0.0; 3]; count];
            let mut vjp_u_r = vec![0.0; params.len()];
            sp_r.vjp_jets_batch_with_workspace_into(
                &params,
                order,
                &cots_r,
                &mut vjp_ctrl_r,
                &mut vjp_u_r,
                &mut ws_r,
            )
            .unwrap();
            let rmat_r = csr_rmatvec(&csr_r, &bar_y_r);
            for c in 0..count {
                let got = [rmat_r[c * 3], rmat_r[c * 3 + 1], rmat_r[c * 3 + 2]];
                let sc = 1.0 + vec_norm(&vjp_ctrl_r[c]);
                assert!(vec_diff_norm(&got, &vjp_ctrl_r[c]) <= 64.0 * EPS * sc);
            }

            let csr_t = if order == 0 {
                let p_csr = sp_t.pose_jacobian_csr(&params).unwrap();
                let j_csr = sp_t.jet_jacobian_csr(&params, 0).unwrap();
                assert_eq!(p_csr, j_csr);
                p_csr
            } else {
                sp_t.jet_jacobian_csr(&params, order).unwrap()
            };
            verify_csr_csc_and_faer(&csr_t, &d_ctrl_t_flat);

            let y_t = csr_matvec(&csr_t, &d_ctrl_t_flat);
            for (m, &u) in params.iter().enumerate() {
                let (_, first, _) = sp_t
                    .jet_jacobians_active_with_workspace_into(
                        u,
                        order,
                        Side::Right,
                        &mut blocks_t,
                        &mut ws_t,
                    )
                    .unwrap();
                for row in 0..6 {
                    let g_row = m * 6 + row;
                    let start = csr_t.indptr[g_row];
                    let end = csr_t.indptr[g_row + 1];
                    assert_eq!(end - start, (degree + 1) * 6);
                    let mut idx = start;
                    for (k, blk) in blocks_t.iter().enumerate() {
                        for col in 0..6 {
                            assert_eq!(csr_t.indices[idx], (first + k) * 6 + col);
                            assert!((csr_t.data[idx] - blk[row][col]).abs() <= 16.0 * EPS);
                            idx += 1;
                        }
                    }
                }
                let (_, tan) = sp_t.jvp_jet(u, order, &d_ctrl_t, 0.0).unwrap();
                let expected = match order {
                    0 => tan.pose,
                    1 => tan.vel,
                    2 => tan.acc,
                    3 => tan.jerk,
                    _ => unreachable!(),
                };
                let got = [
                    y_t[m * 6],
                    y_t[m * 6 + 1],
                    y_t[m * 6 + 2],
                    y_t[m * 6 + 3],
                    y_t[m * 6 + 4],
                    y_t[m * 6 + 5],
                ];
                let sc = 1.0 + vec_norm(&expected);
                assert!(vec_diff_norm(&got, &expected) <= 64.0 * EPS * sc);
            }

            let bar_y_t: Vec<f64> = (0..params.len() * 6)
                .map(|_| rng.uniform(-0.8, 0.8))
                .collect();
            let cots_t: Vec<SE3JetCotangent> = (0..params.len())
                .map(|m| {
                    let v = [
                        bar_y_t[m * 6],
                        bar_y_t[m * 6 + 1],
                        bar_y_t[m * 6 + 2],
                        bar_y_t[m * 6 + 3],
                        bar_y_t[m * 6 + 4],
                        bar_y_t[m * 6 + 5],
                    ];
                    let mut c = SE3JetCotangent::default();
                    match order {
                        0 => c.pose = v,
                        1 => c.vel = v,
                        2 => c.acc = v,
                        3 => c.jerk = v,
                        _ => unreachable!(),
                    }
                    c
                })
                .collect();
            let mut vjp_ctrl_t = vec![[0.0; 6]; count];
            let mut vjp_u_t = vec![0.0; params.len()];
            sp_t.vjp_jets_batch_with_workspace_into(
                &params,
                order,
                &cots_t,
                &mut vjp_ctrl_t,
                &mut vjp_u_t,
                &mut ws_t,
            )
            .unwrap();
            let rmat_t = csr_rmatvec(&csr_t, &bar_y_t);
            for c in 0..count {
                let got = [
                    rmat_t[c * 6],
                    rmat_t[c * 6 + 1],
                    rmat_t[c * 6 + 2],
                    rmat_t[c * 6 + 3],
                    rmat_t[c * 6 + 4],
                    rmat_t[c * 6 + 5],
                ];
                let sc = 1.0 + vec_norm(&vjp_ctrl_t[c]);
                assert!(vec_diff_norm(&got, &vjp_ctrl_t[c]) <= 64.0 * EPS * sc);
            }
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_batch_vjp_parity_and_bitwise_repeatability() {
    let mut rng = Rng64(0x9A5A_0004);
    let m = 320usize;
    let params: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();

    for &degree in &[3usize, 5, 18] {
        let count = degree + 8;
        let sp_r = SO3Spline::uniform_clamped(degree, rng.so3_poses(count, 0.05, 0.8)).unwrap();
        let sp_t = SE3Spline::uniform_clamped(degree, rng.se3_poses(count, 0.05, 0.8)).unwrap();
        let mut ws_r = sp_r.diff_workspace().unwrap();
        let mut ws_t = sp_t.diff_workspace().unwrap();

        let cots_r: Vec<SO3JetCotangent> = (0..m)
            .map(|_| SO3JetCotangent {
                pose: rng.vec3(0.7),
                vel: rng.vec3(0.7),
                acc: rng.vec3(0.7),
                jerk: rng.vec3(0.7),
            })
            .collect();
        let cots_t: Vec<SE3JetCotangent> = (0..m)
            .map(|_| SE3JetCotangent {
                pose: rng.vec6(0.7),
                vel: rng.vec6(0.7),
                acc: rng.vec6(0.7),
                jerk: rng.vec6(0.7),
            })
            .collect();

        for max_order in 0..=3 {
            let mut ser_ctrl_r = vec![[0.0; 3]; count];
            let mut ser_u_r = vec![0.0; m];
            sp_r.vjp_jets_batch_with_workspace_into(
                &params,
                max_order,
                &cots_r,
                &mut ser_ctrl_r,
                &mut ser_u_r,
                &mut ws_r,
            )
            .unwrap();

            let mut par_ctrl_r0 = vec![[0.0; 3]; count];
            let mut par_u_r0 = vec![0.0; m];
            sp_r.vjp_jets_batch_into(&params, max_order, &cots_r, &mut par_ctrl_r0, &mut par_u_r0)
                .unwrap();

            for (a, b) in ser_ctrl_r.iter().zip(par_ctrl_r0.iter()) {
                assert!(vec_diff_norm(a, b) <= 64.0 * EPS * (1.0 + vec_norm(a)));
            }
            for (&a, &b) in ser_u_r.iter().zip(par_u_r0.iter()) {
                assert!((a - b).abs() <= 64.0 * EPS * (1.0 + a.abs()));
            }

            for _ in 0..4 {
                let mut par_ctrl_r = vec![[0.0; 3]; count];
                let mut par_u_r = vec![0.0; m];
                sp_r.vjp_jets_batch_into(
                    &params,
                    max_order,
                    &cots_r,
                    &mut par_ctrl_r,
                    &mut par_u_r,
                )
                .unwrap();
                for (a, b) in par_ctrl_r0.iter().zip(par_ctrl_r.iter()) {
                    for i in 0..3 {
                        assert_eq!(a[i].to_bits(), b[i].to_bits());
                    }
                }
                for (&a, &b) in par_u_r0.iter().zip(par_u_r.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }

            let mut ser_ctrl_t = vec![[0.0; 6]; count];
            let mut ser_u_t = vec![0.0; m];
            sp_t.vjp_jets_batch_with_workspace_into(
                &params,
                max_order,
                &cots_t,
                &mut ser_ctrl_t,
                &mut ser_u_t,
                &mut ws_t,
            )
            .unwrap();

            let mut par_ctrl_t0 = vec![[0.0; 6]; count];
            let mut par_u_t0 = vec![0.0; m];
            sp_t.vjp_jets_batch_into(&params, max_order, &cots_t, &mut par_ctrl_t0, &mut par_u_t0)
                .unwrap();

            for (a, b) in ser_ctrl_t.iter().zip(par_ctrl_t0.iter()) {
                assert!(vec_diff_norm(a, b) <= 64.0 * EPS * (1.0 + vec_norm(a)));
            }
            for (&a, &b) in ser_u_t.iter().zip(par_u_t0.iter()) {
                assert!((a - b).abs() <= 64.0 * EPS * (1.0 + a.abs()));
            }

            for _ in 0..4 {
                let mut par_ctrl_t = vec![[0.0; 6]; count];
                let mut par_u_t = vec![0.0; m];
                sp_t.vjp_jets_batch_into(
                    &params,
                    max_order,
                    &cots_t,
                    &mut par_ctrl_t,
                    &mut par_u_t,
                )
                .unwrap();
                for (a, b) in par_ctrl_t0.iter().zip(par_ctrl_t.iter()) {
                    for i in 0..6 {
                        assert_eq!(a[i].to_bits(), b[i].to_bits());
                    }
                }
                for (&a, &b) in par_u_t0.iter().zip(par_u_t.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }
    }
}
