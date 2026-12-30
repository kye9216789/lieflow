use std::f64::consts::PI;

use rtgeomdl_basis::Side;

use crate::diff::la::vec_dot;
use crate::diff::{SE3JetCotangent, SE3JetTangent, SO3JetCotangent, SO3JetTangent};
use crate::lie::se3::SE3;
use crate::lie::so3::SO3;
use crate::spline::{SE3Spline, SO3Spline};

const EPS: f64 = f64::EPSILON;

struct Xorshift64(u64);

impl Xorshift64 {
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
            let n = vec_dot(&v, &v).sqrt();
            if n > 1e-6 {
                return [v[0] / n, v[1] / n, v[2] / n];
            }
        }
    }

    fn so3_poses(&mut self, count: usize, angle_lo: f64, angle_hi: f64) -> Vec<SO3> {
        let mut out = Vec::with_capacity(count);
        let mut cur = SO3::exp(&self.vec3(0.8)).unwrap();
        out.push(cur);
        for _ in 1..count {
            let axis = self.unit3();
            let angle = self.uniform(angle_lo, angle_hi);
            let step = SO3::exp(&[axis[0] * angle, axis[1] * angle, axis[2] * angle]).unwrap();
            cur = cur.compose(&step);
            out.push(cur);
        }
        out
    }

    fn se3_poses(&mut self, count: usize, angle_lo: f64, angle_hi: f64) -> Vec<SE3> {
        let rots = self.so3_poses(count, angle_lo, angle_hi);
        let mut out = Vec::with_capacity(count);
        let mut t = self.vec3(1.0);
        for r in rots {
            out.push(SE3::from_rot_trans(r, t).unwrap());
            let dt = self.vec3(1.2);
            t = [t[0] + dt[0], t[1] + dt[1], t[2] + dt[2]];
        }
        out
    }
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

#[test]
fn lie_bracket_and_adjoint_transpose_identities() {
    let mut rng = Xorshift64(0xD1FF_0001);
    for _ in 0..200 {
        let u3 = rng.vec3(2.0);
        let v3 = rng.vec3(2.0);
        let z3 = rng.vec3(2.0);
        let lhs3 = vec_dot(&SO3::lie_bracket(&u3, &v3), &z3);
        let rhs3 = vec_dot(&v3, &SO3::lie_bracket_transpose(&u3, &z3));
        let scale3 = 1.0 + vec_norm(&u3) * vec_norm(&v3) * vec_norm(&z3);
        assert!((lhs3 - rhs3).abs() <= 16.0 * EPS * scale3);

        let r = SO3::exp(&rng.vec3(1.5)).unwrap();
        let ad_lhs3 = vec_dot(&r.inverse().act(&v3), &z3);
        let ad_rhs3 = vec_dot(&v3, &r.adjoint_inv_transpose_apply(&z3));
        let ad_scale3 = 1.0 + vec_norm(&v3) * vec_norm(&z3);
        assert!((ad_lhs3 - ad_rhs3).abs() <= 16.0 * EPS * ad_scale3);

        let u6 = rng.vec6(2.0);
        let v6 = rng.vec6(2.0);
        let z6 = rng.vec6(2.0);
        let lhs6 = vec_dot(&SE3::lie_bracket(&u6, &v6), &z6);
        let rhs6 = vec_dot(&v6, &SE3::lie_bracket_transpose(&u6, &z6));
        let scale6 = 1.0 + vec_norm(&u6) * vec_norm(&v6) * vec_norm(&z6);
        assert!((lhs6 - rhs6).abs() <= 16.0 * EPS * scale6);

        let t = SE3::from_rot_trans(r, rng.vec3(3.0)).unwrap();
        let ad_lhs6 = vec_dot(&t.adjoint_inv_apply(&v6), &z6);
        let ad_rhs6 = vec_dot(&v6, &t.adjoint_inv_transpose_apply(&z6));
        let ad_scale6 = 1.0 + (1.0 + vec_norm(&t.translation())) * vec_norm(&v6) * vec_norm(&z6);
        assert!((ad_lhs6 - ad_rhs6).abs() <= 32.0 * EPS * ad_scale6);
    }
}

#[test]
fn du_tangent_matches_jet_time_derivatives() {
    let mut rng = Xorshift64(0xD1FF_0002);
    for degree in 1..=5 {
        let count = degree + 6;
        let sp_r = SO3Spline::uniform_clamped(degree, rng.so3_poses(count, 0.05, 1.8)).unwrap();
        let sp_t = SE3Spline::uniform_clamped(degree, rng.se3_poses(count, 0.05, 1.8)).unwrap();
        let zero_r = vec![[0.0; 3]; count];
        let zero_t = vec![[0.0; 6]; count];
        for &u in &[0.0, 0.17, 0.43, 0.79, 1.0] {
            let (jet_r, tan_r) = sp_r.jvp_jet(u, 3, &zero_r, 1.0).unwrap();
            let scale_r = 1.0 + vec_norm(&jet_r.vel) + vec_norm(&jet_r.acc) + vec_norm(&jet_r.jerk);
            assert!(vec_diff_norm(&tan_r.pose, &jet_r.vel) <= 32.0 * EPS * scale_r);
            assert!(vec_diff_norm(&tan_r.vel, &jet_r.acc) <= 32.0 * EPS * scale_r);
            assert!(vec_diff_norm(&tan_r.acc, &jet_r.jerk) <= 32.0 * EPS * scale_r);

            let (jet_t, tan_t) = sp_t.jvp_jet(u, 3, &zero_t, 1.0).unwrap();
            let scale_t = 1.0 + vec_norm(&jet_t.vel) + vec_norm(&jet_t.acc) + vec_norm(&jet_t.jerk);
            assert!(vec_diff_norm(&tan_t.pose, &jet_t.vel) <= 64.0 * EPS * scale_t);
            assert!(vec_diff_norm(&tan_t.vel, &jet_t.acc) <= 64.0 * EPS * scale_t);
            assert!(vec_diff_norm(&tan_t.acc, &jet_t.jerk) <= 64.0 * EPS * scale_t);
        }
    }
}

#[test]
fn clamped_endpoint_pose_jacobian_is_identity_on_boundary_ctrl() {
    let mut rng = Xorshift64(0xD1FF_0003);
    for degree in 1..=5 {
        let count = degree + 5;
        let sp_r = SO3Spline::uniform_clamped(degree, rng.so3_poses(count, 0.1, 2.2)).unwrap();
        let mut ws_r = sp_r.diff_workspace().unwrap();
        let mut jac_r = vec![[[0.0; 3]; 3]; degree + 1];

        let (_, first0, _) = sp_r
            .pose_jacobian_active_with_workspace_into(0.0, Side::Right, &mut jac_r, &mut ws_r)
            .unwrap();
        assert_eq!(first0, 0);
        for (k, blk) in jac_r.iter().enumerate() {
            for (i, row) in blk.iter().enumerate() {
                for (j, &val) in row.iter().enumerate() {
                    let expected = if k == 0 && i == j { 1.0 } else { 0.0 };
                    assert!((val - expected).abs() <= 32.0 * EPS);
                }
            }
        }

        let (_, first1, _) = sp_r
            .pose_jacobian_active_with_workspace_into(1.0, Side::Right, &mut jac_r, &mut ws_r)
            .unwrap();
        assert_eq!(first1, count - degree - 1);
        for (k, blk) in jac_r.iter().enumerate() {
            for (i, row) in blk.iter().enumerate() {
                for (j, &val) in row.iter().enumerate() {
                    let expected = if k == degree && i == j { 1.0 } else { 0.0 };
                    assert!((val - expected).abs() <= 64.0 * EPS);
                }
            }
        }

        let sp_t = SE3Spline::uniform_clamped(degree, rng.se3_poses(count, 0.1, 2.2)).unwrap();
        let mut ws_t = sp_t.diff_workspace().unwrap();
        let mut jac_t = vec![[[0.0; 6]; 6]; degree + 1];
        let (_, first1_t, _) = sp_t
            .pose_jacobian_active_with_workspace_into(1.0, Side::Right, &mut jac_t, &mut ws_t)
            .unwrap();
        assert_eq!(first1_t, count - degree - 1);
        for (k, blk) in jac_t.iter().enumerate() {
            for (i, row) in blk.iter().enumerate() {
                for (j, &val) in row.iter().enumerate() {
                    let expected = if k == degree && i == j { 1.0 } else { 0.0 };
                    assert!((val - expected).abs() <= 256.0 * EPS);
                }
            }
        }
    }
}

#[test]
fn near_pi_and_small_angle_adjoint_inner_product() {
    let mut rng = Xorshift64(0xD1FF_0004);
    for &(angle_lo, angle_hi) in &[(1e-9, 1e-6), (PI - 1e-2, PI - 1e-4)] {
        let count = 9;
        let sp_r = SO3Spline::uniform_clamped(3, rng.so3_poses(count, angle_lo, angle_hi)).unwrap();
        let sp_t = SE3Spline::uniform_clamped(3, rng.se3_poses(count, angle_lo, angle_hi)).unwrap();
        let d_ctrl_r: Vec<[f64; 3]> = (0..count).map(|_| rng.vec3(1.0)).collect();
        let d_ctrl_t: Vec<[f64; 6]> = (0..count).map(|_| rng.vec6(1.0)).collect();
        let d_u = rng.uniform(-1.0, 1.0);
        let cot_r = SO3JetCotangent {
            pose: rng.vec3(1.0),
            vel: rng.vec3(1.0),
            acc: rng.vec3(1.0),
            jerk: rng.vec3(1.0),
        };
        let cot_t = SE3JetCotangent {
            pose: rng.vec6(1.0),
            vel: rng.vec6(1.0),
            acc: rng.vec6(1.0),
            jerk: rng.vec6(1.0),
        };

        for max_order in 0..=3 {
            let u = 0.42;
            let (_, tan_r) = sp_r.jvp_jet(u, max_order, &d_ctrl_r, d_u).unwrap();
            let (_, bar_r, bar_u_r) = sp_r.vjp_jet(u, max_order, &cot_r).unwrap();
            let lhs_r = so3_tan_dot_cot(&tan_r, &cot_r, max_order);
            let rhs_r: f64 = d_ctrl_r
                .iter()
                .zip(bar_r.iter())
                .map(|(a, b)| vec_dot(a, b))
                .sum::<f64>()
                + d_u * bar_u_r;
            let scale_r = 1.0 + lhs_r.abs() + rhs_r.abs();
            assert!((lhs_r - rhs_r).abs() <= 64.0 * EPS * scale_r);

            let (_, tan_t) = sp_t.jvp_jet(u, max_order, &d_ctrl_t, d_u).unwrap();
            let (_, bar_t, bar_u_t) = sp_t.vjp_jet(u, max_order, &cot_t).unwrap();
            let lhs_t = se3_tan_dot_cot(&tan_t, &cot_t, max_order);
            let rhs_t: f64 = d_ctrl_t
                .iter()
                .zip(bar_t.iter())
                .map(|(a, b)| vec_dot(a, b))
                .sum::<f64>()
                + d_u * bar_u_t;
            let scale_t = 1.0 + lhs_t.abs() + rhs_t.abs();
            assert!((lhs_t - rhs_t).abs() <= 64.0 * EPS * scale_t);
        }
    }
}

#[test]
fn oversized_csr_capacity_is_fallible() {
    assert_eq!(
        super::reserved::<f64>(usize::MAX),
        Err(crate::LieError::NumericalOverflow)
    );
}
