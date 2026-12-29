use rtgeomdl_basis::basis::{
    basis_funs, basis_funs_into, ders_basis_funs, find_span, find_span_side, Side,
};
use rtgeomdl_basis::knot::generate_uniform;

use crate::spline::cumulative::{basis_funs_with_scratch, ders_basis_funs_with_scratch};

use crate::lie::mat::{mat3_mul, mat3_sub, mat4_mul, mat6_mul_vec};
use crate::lie::se3::SE3;
use crate::lie::so3::SO3;
use crate::spline::cumulative::SplineWorkspace;
use crate::spline::{SE3Spline, SO3Spline};

const EPS: f64 = f64::EPSILON;

fn vec_diff_norm<const N: usize>(a: &[f64; N], b: &[f64; N]) -> f64 {
    let mut s = 0.0;
    for i in 0..N {
        let d = a[i] - b[i];
        s += d * d;
    }
    s.sqrt()
}

fn vec_norm<const N: usize>(a: &[f64; N]) -> f64 {
    let mut s = 0.0;
    for &x in a {
        s += x * x;
    }
    s.sqrt()
}

fn vec_add<const N: usize>(a: &[f64; N], b: &[f64; N]) -> [f64; N] {
    let mut out = [0.0; N];
    for i in 0..N {
        out[i] = a[i] + b[i];
    }
    out
}

fn so3_dist(a: &SO3, b: &SO3) -> f64 {
    vec_norm(&a.rminus(b))
}

fn se3_dist(a: &SE3, b: &SE3) -> f64 {
    vec_norm(&a.rminus(b).unwrap())
}

#[test]
fn lie_brackets_match_matrix_commutator_and_jacobi_identity() {
    let a3 = [0.7, -1.3, 0.4];
    let b3 = [-0.5, 0.9, 1.1];
    let c3 = [1.2, 0.2, -0.8];

    let hat_a3 = SO3::hat(&a3);
    let hat_b3 = SO3::hat(&b3);
    let comm3 = mat3_sub(&mat3_mul(&hat_a3, &hat_b3), &mat3_mul(&hat_b3, &hat_a3));
    let br3 = SO3::lie_bracket(&a3, &b3);
    let scale3 = 1.0 + vec_norm(&a3) * vec_norm(&b3);
    assert!(vec_diff_norm(&br3, &SO3::vee(&comm3)) <= 16.0 * EPS * scale3);

    let j3 = vec_add(
        &vec_add(
            &SO3::lie_bracket(&a3, &SO3::lie_bracket(&b3, &c3)),
            &SO3::lie_bracket(&b3, &SO3::lie_bracket(&c3, &a3)),
        ),
        &SO3::lie_bracket(&c3, &SO3::lie_bracket(&a3, &b3)),
    );
    let jacobi_scale3 = 1.0 + vec_norm(&a3) * vec_norm(&b3) * vec_norm(&c3);
    assert!(vec_norm(&j3) <= 32.0 * EPS * jacobi_scale3);

    let a6 = [0.6, -0.4, 1.5, 0.7, -1.3, 0.4];
    let b6 = [-1.1, 0.8, 0.3, -0.5, 0.9, 1.1];
    let c6 = [0.2, 1.4, -0.9, 1.2, 0.2, -0.8];

    let hat_a6 = SE3::hat(&a6);
    let hat_b6 = SE3::hat(&b6);
    let ab6 = mat4_mul(&hat_a6, &hat_b6);
    let ba6 = mat4_mul(&hat_b6, &hat_a6);
    let mut comm6 = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            comm6[i][j] = ab6[i][j] - ba6[i][j];
        }
    }
    let br6 = SE3::lie_bracket(&a6, &b6);
    let scale6 = 1.0 + vec_norm(&a6) * vec_norm(&b6);
    assert!(vec_diff_norm(&br6, &SE3::vee(&comm6)) <= 16.0 * EPS * scale6);

    let j6 = vec_add(
        &vec_add(
            &SE3::lie_bracket(&a6, &SE3::lie_bracket(&b6, &c6)),
            &SE3::lie_bracket(&b6, &SE3::lie_bracket(&c6, &a6)),
        ),
        &SE3::lie_bracket(&c6, &SE3::lie_bracket(&a6, &b6)),
    );
    let jacobi_scale6 = 1.0 + vec_norm(&a6) * vec_norm(&b6) * vec_norm(&c6);
    assert!(vec_norm(&j6) <= 32.0 * EPS * jacobi_scale6);

    let t = SE3::exp(&a6).unwrap();
    let ad_m = t.adjoint();
    let ad_inv_m = t.inverse().adjoint();
    assert!(vec_diff_norm(&t.adjoint_apply(&b6), &mat6_mul_vec(&ad_m, &b6)) <= 16.0 * EPS * scale6);
    assert!(
        vec_diff_norm(&t.adjoint_inv_apply(&b6), &mat6_mul_vec(&ad_inv_m, &b6))
            <= 16.0 * EPS * scale6
    );
}

#[test]
fn cumulative_basis_partition_monotonicity_and_fd() {
    let knots = [0.0, 0.0, 0.0, 0.0, 0.2, 0.55, 0.8, 1.0, 1.0, 1.0, 1.0];
    let p = 3;
    let n = knots.len() - p - 2;
    let stride = p + 1;
    let mut ws = SplineWorkspace::new(&knots, p).unwrap();
    let h = 1e-6;

    for step in 1..20 {
        let u = step as f64 / 20.0;
        if (u - 0.2).abs() < 2e-5 || (u - 0.55).abs() < 2e-5 || (u - 0.8).abs() < 2e-5 {
            continue;
        }
        let span = find_span(n, p, u, &knots).unwrap();
        let cum = ws.eval_cumulative(span, u, 3).unwrap().to_vec();
        let ders = ders_basis_funs(span, u, p, 3, &knots).unwrap();

        assert!((cum[0] - 1.0).abs() <= 16.0 * EPS);
        for r in 1..=3 {
            let row_l1: f64 = ders[r * stride..(r + 1) * stride]
                .iter()
                .map(|x| x.abs())
                .sum::<f64>()
                .max(1.0);
            assert!(cum[r * stride].abs() <= 16.0 * EPS * row_l1);
        }
        for j in 0..p {
            assert!(cum[j] >= cum[j + 1] - 16.0 * EPS);
            assert!(cum[j + 1] >= -16.0 * EPS);
        }

        for r in 0..=3 {
            let row_l1: f64 = ders[r * stride..(r + 1) * stride]
                .iter()
                .map(|x| x.abs())
                .sum::<f64>()
                .max(1.0);
            for j in 0..=p {
                let expected: f64 = ders[r * stride + j..r * stride + stride].iter().sum();
                assert!((cum[r * stride + j] - expected).abs() <= 16.0 * EPS * row_l1);
            }
        }

        let sp_p = find_span(n, p, u + h, &knots).unwrap();
        let sp_m = find_span(n, p, u - h, &knots).unwrap();
        if sp_p == span && sp_m == span {
            let cp = ws.eval_cumulative(span, u + h, 2).unwrap().to_vec();
            let cm = ws.eval_cumulative(span, u - h, 2).unwrap().to_vec();
            for r in 0..=2 {
                for j in 1..=p {
                    let fd = (cp[r * stride + j] - cm[r * stride + j]) / (2.0 * h);
                    let analytic = cum[(r + 1) * stride + j];
                    let scale = analytic.abs().max(1.0);
                    assert!((fd - analytic).abs() <= 1e-7 * scale);
                }
            }
        }
    }
}

#[test]
fn constant_spline_zero_derivatives() {
    let r0 = SO3::exp(&[0.4, -0.7, 0.9]).unwrap();
    let t0 = SE3::exp(&[1.2, -0.5, 0.8, 0.4, -0.7, 0.9]).unwrap();

    for p in 1..=5 {
        let count = p + 4;
        let so3_sp = SO3Spline::uniform_clamped(p, vec![r0; count]).unwrap();
        let se3_sp = SE3Spline::uniform_clamped(p, vec![t0; count]).unwrap();

        for step in 0..=10 {
            let u = step as f64 / 10.0;
            let j_r = so3_sp.eval_jet(u, 3).unwrap();
            assert!(so3_dist(&j_r.pose, &r0) <= 16.0 * EPS);
            assert!(vec_norm(&j_r.vel) <= 16.0 * EPS);
            assert!(vec_norm(&j_r.acc) <= 16.0 * EPS);
            assert!(vec_norm(&j_r.jerk) <= 16.0 * EPS);

            let j_t = se3_sp.eval_jet(u, 3).unwrap();
            assert!(se3_dist(&j_t.pose, &t0) <= 16.0 * EPS);
            assert!(vec_norm(&j_t.vel) <= 16.0 * EPS);
            assert!(vec_norm(&j_t.acc) <= 16.0 * EPS);
            assert!(vec_norm(&j_t.jerk) <= 16.0 * EPS);
        }
    }
}

#[test]
fn constant_velocity_geodesic_screw_uniform_open() {
    let dt = 0.25;
    let t0_param = 1.5;
    let r_base = SO3::exp(&[0.3, -0.5, 0.2]).unwrap();
    let d_omega = [0.15, -0.22, 0.18];
    let t_base = SE3::exp(&[0.8, -1.1, 0.4, 0.3, -0.5, 0.2]).unwrap();
    let d_xi = [0.3, -0.4, 0.25, 0.15, -0.22, 0.18];

    for p in 1..=5 {
        let count = p + 5;
        let r_poses: Vec<SO3> = (0..count)
            .map(|i| {
                let s = i as f64;
                r_base
                    .compose(&SO3::exp(&[s * d_omega[0], s * d_omega[1], s * d_omega[2]]).unwrap())
            })
            .collect();
        let t_poses: Vec<SE3> = (0..count)
            .map(|i| {
                let s = i as f64;
                let mut v = [0.0; 6];
                for k in 0..6 {
                    v[k] = s * d_xi[k];
                }
                t_base.compose(&SE3::exp(&v).unwrap())
            })
            .collect();

        let so3_sp = SO3Spline::uniform_open(p, r_poses, dt, t0_param).unwrap();
        let se3_sp = SE3Spline::uniform_open(p, t_poses, dt, t0_param).unwrap();
        let (u_min, u_max) = so3_sp.domain();
        assert!((u_min - t0_param).abs() <= 16.0 * EPS);
        assert!((u_max - (t0_param + (count - p) as f64 * dt)).abs() <= 16.0 * EPS);

        let exp_vel_r = [d_omega[0] / dt, d_omega[1] / dt, d_omega[2] / dt];
        let mut exp_vel_t = [0.0; 6];
        for k in 0..6 {
            exp_vel_t[k] = d_xi[k] / dt;
        }

        for step in 0..=20 {
            let u = u_min + (u_max - u_min) * (step as f64 / 20.0);
            let alpha = (u - t0_param) / dt + 0.5 * (p as f64 - 1.0);
            let exp_pose_r = r_base.compose(
                &SO3::exp(&[alpha * d_omega[0], alpha * d_omega[1], alpha * d_omega[2]]).unwrap(),
            );
            let mut alpha_xi = [0.0; 6];
            for k in 0..6 {
                alpha_xi[k] = alpha * d_xi[k];
            }
            let exp_pose_t = t_base.compose(&SE3::exp(&alpha_xi).unwrap());

            let j_r = so3_sp.eval_jet(u, 3).unwrap();
            assert!(so3_dist(&j_r.pose, &exp_pose_r) <= 64.0 * EPS * (1.0 + alpha.abs()));
            assert!(
                vec_diff_norm(&j_r.vel, &exp_vel_r) <= 32.0 * EPS * (1.0 + vec_norm(&exp_vel_r))
            );
            assert!(vec_norm(&j_r.acc) <= 32.0 * EPS * (1.0 + vec_norm(&exp_vel_r) / dt));
            assert!(vec_norm(&j_r.jerk) <= 64.0 * EPS * (1.0 + vec_norm(&exp_vel_r) / (dt * dt)));

            let j_t = se3_sp.eval_jet(u, 3).unwrap();
            assert!(se3_dist(&j_t.pose, &exp_pose_t) <= 128.0 * EPS * (1.0 + alpha.abs()));
            assert!(
                vec_diff_norm(&j_t.vel, &exp_vel_t) <= 32.0 * EPS * (1.0 + vec_norm(&exp_vel_t))
            );
            assert!(vec_norm(&j_t.acc) <= 64.0 * EPS * (1.0 + vec_norm(&exp_vel_t) / dt));
            assert!(vec_norm(&j_t.jerk) <= 128.0 * EPS * (1.0 + vec_norm(&exp_vel_t) / (dt * dt)));
        }
    }
}

#[test]
fn degree_one_piecewise_geodesic_exact() {
    let knots = vec![0.0, 0.0, 0.3, 1.1, 2.0, 2.0];
    let r_poses = vec![
        SO3::exp(&[0.1, -0.2, 0.3]).unwrap(),
        SO3::exp(&[-0.4, 0.6, -0.2]).unwrap(),
        SO3::exp(&[0.8, 0.1, 0.5]).unwrap(),
        SO3::exp(&[-0.2, -0.7, 0.9]).unwrap(),
    ];
    let t_poses: Vec<SE3> = r_poses
        .iter()
        .enumerate()
        .map(|(i, &r)| {
            SE3::from_rot_trans(r, [i as f64 * 0.5, -(i as f64), 0.3 * i as f64]).unwrap()
        })
        .collect();

    let so3_sp = SO3Spline::new(1, knots.clone(), r_poses.clone()).unwrap();
    let se3_sp = SE3Spline::new(1, knots.clone(), t_poses.clone()).unwrap();

    for seg in 0..3 {
        let u0 = knots[seg + 1];
        let u1 = knots[seg + 2];
        let h = u1 - u0;
        let omega_r = r_poses[seg + 1].rminus(&r_poses[seg]);
        let omega_t = t_poses[seg + 1].rminus(&t_poses[seg]).unwrap();
        for frac in [0.1, 0.5, 0.85] {
            let u = u0 + frac * h;
            let exp_r = r_poses[seg].compose(
                &SO3::exp(&[frac * omega_r[0], frac * omega_r[1], frac * omega_r[2]]).unwrap(),
            );
            let j_r = so3_sp.eval_jet(u, 3).unwrap();
            assert!(so3_dist(&j_r.pose, &exp_r) <= 16.0 * EPS);
            assert!(
                vec_diff_norm(&j_r.vel, &[omega_r[0] / h, omega_r[1] / h, omega_r[2] / h])
                    <= 16.0 * EPS * (1.0 + vec_norm(&omega_r) / h)
            );
            assert!(vec_norm(&j_r.acc) <= 16.0 * EPS);
            assert!(vec_norm(&j_r.jerk) <= 16.0 * EPS);

            let mut scaled_t = [0.0; 6];
            let mut vel_t = [0.0; 6];
            for k in 0..6 {
                scaled_t[k] = frac * omega_t[k];
                vel_t[k] = omega_t[k] / h;
            }
            let exp_t = t_poses[seg].compose(&SE3::exp(&scaled_t).unwrap());
            let j_t = se3_sp.eval_jet(u, 3).unwrap();
            assert!(se3_dist(&j_t.pose, &exp_t) <= 32.0 * EPS);
            assert!(vec_diff_norm(&j_t.vel, &vel_t) <= 32.0 * EPS * (1.0 + vec_norm(&vel_t)));
            assert!(vec_norm(&j_t.acc) <= 16.0 * EPS);
            assert!(vec_norm(&j_t.jerk) <= 16.0 * EPS);
        }
    }
}

#[test]
fn commuting_axis_so3_and_pure_translation_se3_match_euclidean_bspline() {
    let knots = vec![0.0, 0.0, 0.0, 0.0, 0.25, 0.6, 1.0, 1.0, 1.0, 1.0];
    let p = 3;
    let n = knots.len() - p - 2;
    let stride = p + 1;

    let axis = [
        1.0 / 3.0_f64.sqrt(),
        -1.0 / 3.0_f64.sqrt(),
        1.0 / 3.0_f64.sqrt(),
    ];
    let angles = [-0.8, -0.2, 0.3, 0.7, 0.1, 0.9];
    let r_poses: Vec<SO3> = angles
        .iter()
        .map(|&a| SO3::exp(&[axis[0] * a, axis[1] * a, axis[2] * a]).unwrap())
        .collect();
    let so3_sp = SO3Spline::new(p, knots.clone(), r_poses).unwrap();

    let pts = [
        [0.0, 1.0, -0.5],
        [1.2, 0.3, 0.7],
        [2.5, -1.0, 1.8],
        [3.1, 0.8, 2.2],
        [4.0, 2.0, 0.5],
        [5.2, -0.4, -1.2],
    ];
    let t_poses: Vec<SE3> = pts
        .iter()
        .map(|&pt| SE3::from_rot_trans(SO3::identity(), pt).unwrap())
        .collect();
    let se3_sp = SE3Spline::new(p, knots.clone(), t_poses).unwrap();

    for step in 0..=20 {
        let u = step as f64 / 20.0;
        let span = find_span(n, p, u, &knots).unwrap();
        let ders = ders_basis_funs(span, u, p, 3, &knots).unwrap();

        let mut theta_d = [0.0; 4];
        let mut p_d = [[0.0; 3]; 4];
        for r in 0..=3 {
            for j in 0..=p {
                let w = ders[r * stride + j];
                theta_d[r] += w * angles[span - p + j];
                for c in 0..3 {
                    p_d[r][c] += w * pts[span - p + j][c];
                }
            }
        }

        let j_r = so3_sp.eval_jet(u, 3).unwrap();
        let exp_r = SO3::exp(&[
            axis[0] * theta_d[0],
            axis[1] * theta_d[0],
            axis[2] * theta_d[0],
        ])
        .unwrap();
        assert!(so3_dist(&j_r.pose, &exp_r) <= 32.0 * EPS);
        for (got, &dval) in [j_r.vel, j_r.acc, j_r.jerk].iter().zip(&theta_d[1..]) {
            let expected = [axis[0] * dval, axis[1] * dval, axis[2] * dval];
            let scale = 1.0 + dval.abs();
            assert!(vec_diff_norm(got, &expected) <= 64.0 * EPS * scale);
        }

        let j_t = se3_sp.eval_jet(u, 3).unwrap();
        assert!(
            vec_diff_norm(&j_t.pose.translation(), &p_d[0])
                <= 32.0 * EPS * (1.0 + vec_norm(&p_d[0]))
        );
        assert!(so3_dist(&j_t.pose.rotation(), &SO3::identity()) <= 16.0 * EPS);
        for (got, expected_v) in [j_t.vel, j_t.acc, j_t.jerk].iter().zip(&p_d[1..]) {
            let expected = [expected_v[0], expected_v[1], expected_v[2], 0.0, 0.0, 0.0];
            let scale = 1.0 + vec_norm(&expected);
            assert!(vec_diff_norm(got, &expected) <= 64.0 * EPS * scale);
        }
    }
}

#[test]
fn clamped_endpoints_left_invariance_and_affine_reparameterization() {
    let r_poses = vec![
        SO3::exp(&[0.2, -0.4, 0.6]).unwrap(),
        SO3::exp(&[-0.5, 0.7, -0.1]).unwrap(),
        SO3::exp(&[0.9, 0.3, -0.8]).unwrap(),
        SO3::exp(&[-0.3, -0.6, 0.5]).unwrap(),
        SO3::exp(&[0.4, 0.8, 0.2]).unwrap(),
        SO3::exp(&[-0.7, 0.2, 0.9]).unwrap(),
    ];
    let t_poses: Vec<SE3> = r_poses
        .iter()
        .enumerate()
        .map(|(i, &r)| {
            let f = i as f64;
            SE3::from_rot_trans(r, [0.5 * f, -0.3 * f * f, 0.4 * (f + 1.0)]).unwrap()
        })
        .collect();

    let knots = vec![0.0, 0.0, 0.0, 0.0, 0.35, 0.75, 1.0, 1.0, 1.0, 1.0];
    let so3_sp = SO3Spline::new(3, knots.clone(), r_poses.clone()).unwrap();
    let se3_sp = SE3Spline::new(3, knots.clone(), t_poses.clone()).unwrap();

    assert!(so3_dist(&so3_sp.eval(0.0).unwrap(), &r_poses[0]) <= 16.0 * EPS);
    assert!(so3_dist(&so3_sp.eval(1.0).unwrap(), r_poses.last().unwrap()) <= 16.0 * EPS);
    assert!(se3_dist(&se3_sp.eval(0.0).unwrap(), &t_poses[0]) <= 32.0 * EPS);
    assert!(se3_dist(&se3_sp.eval(1.0).unwrap(), t_poses.last().unwrap()) <= 32.0 * EPS);

    let g_r = SO3::exp(&[-1.1, 0.7, 0.4]).unwrap();
    let g_t = SE3::exp(&[2.3, -1.7, 0.9, -1.1, 0.7, 0.4]).unwrap();
    let shifted_r: Vec<SO3> = r_poses.iter().map(|r| g_r.compose(r)).collect();
    let shifted_t: Vec<SE3> = t_poses.iter().map(|t| g_t.compose(t)).collect();
    let so3_shifted = SO3Spline::new(3, knots.clone(), shifted_r).unwrap();
    let se3_shifted = SE3Spline::new(3, knots.clone(), shifted_t).unwrap();

    let alpha = 2.75;
    let beta = -1.3;
    let affine_knots: Vec<f64> = knots.iter().map(|&k| alpha * k + beta).collect();
    let so3_aff = SO3Spline::new(3, affine_knots.clone(), r_poses).unwrap();
    let se3_aff = SE3Spline::new(3, affine_knots, t_poses).unwrap();

    for step in 0..=16 {
        let u = step as f64 / 16.0;
        let jr = so3_sp.eval_jet(u, 3).unwrap();
        let jrs = so3_shifted.eval_jet(u, 3).unwrap();
        assert!(so3_dist(&jrs.pose, &g_r.compose(&jr.pose)) <= 32.0 * EPS);
        assert!(vec_diff_norm(&jrs.vel, &jr.vel) <= 64.0 * EPS * (1.0 + vec_norm(&jr.vel)));
        assert!(vec_diff_norm(&jrs.acc, &jr.acc) <= 64.0 * EPS * (1.0 + vec_norm(&jr.acc)));
        assert!(vec_diff_norm(&jrs.jerk, &jr.jerk) <= 128.0 * EPS * (1.0 + vec_norm(&jr.jerk)));

        let jt = se3_sp.eval_jet(u, 3).unwrap();
        let jts = se3_shifted.eval_jet(u, 3).unwrap();
        assert!(se3_dist(&jts.pose, &g_t.compose(&jt.pose)) <= 64.0 * EPS);
        assert!(vec_diff_norm(&jts.vel, &jt.vel) <= 64.0 * EPS * (1.0 + vec_norm(&jt.vel)));
        assert!(vec_diff_norm(&jts.acc, &jt.acc) <= 128.0 * EPS * (1.0 + vec_norm(&jt.acc)));
        assert!(vec_diff_norm(&jts.jerk, &jt.jerk) <= 256.0 * EPS * (1.0 + vec_norm(&jt.jerk)));

        let ua = alpha * u + beta;
        let jra = so3_aff.eval_jet(ua, 3).unwrap();
        assert!(so3_dist(&jra.pose, &jr.pose) <= 64.0 * EPS);
        assert!(
            vec_diff_norm(
                &jra.vel,
                &[jr.vel[0] / alpha, jr.vel[1] / alpha, jr.vel[2] / alpha]
            ) <= 64.0 * EPS * (1.0 + vec_norm(&jr.vel))
        );
        let a2 = alpha * alpha;
        let a3 = a2 * alpha;
        assert!(
            vec_diff_norm(&jra.acc, &[jr.acc[0] / a2, jr.acc[1] / a2, jr.acc[2] / a2])
                <= 128.0 * EPS * (1.0 + vec_norm(&jr.acc))
        );
        assert!(
            vec_diff_norm(
                &jra.jerk,
                &[jr.jerk[0] / a3, jr.jerk[1] / a3, jr.jerk[2] / a3]
            ) <= 256.0 * EPS * (1.0 + vec_norm(&jr.jerk))
        );

        let jta = se3_aff.eval_jet(ua, 3).unwrap();
        assert!(se3_dist(&jta.pose, &jt.pose) <= 64.0 * EPS);
        let mut ev = [0.0; 6];
        let mut ea = [0.0; 6];
        let mut ej = [0.0; 6];
        for k in 0..6 {
            ev[k] = jt.vel[k] / alpha;
            ea[k] = jt.acc[k] / a2;
            ej[k] = jt.jerk[k] / a3;
        }
        assert!(vec_diff_norm(&jta.vel, &ev) <= 64.0 * EPS * (1.0 + vec_norm(&jt.vel)));
        assert!(vec_diff_norm(&jta.acc, &ea) <= 128.0 * EPS * (1.0 + vec_norm(&jt.acc)));
        assert!(vec_diff_norm(&jta.jerk, &ej) <= 256.0 * EPS * (1.0 + vec_norm(&jt.jerk)));
    }
}

#[test]
fn continuity_at_interior_knots_and_multiplicity_side_limits() {
    let poses_r: Vec<SO3> = (0..8)
        .map(|i| {
            let f = i as f64;
            SO3::exp(&[0.3 * (f * 0.7).sin(), 0.4 * (f * 0.5).cos(), 0.25 * f - 0.6]).unwrap()
        })
        .collect();
    let poses_t: Vec<SE3> = poses_r
        .iter()
        .enumerate()
        .map(|(i, &r)| {
            let f = i as f64;
            SE3::from_rot_trans(r, [0.4 * f, (0.6 * f).sin(), -0.2 * f]).unwrap()
        })
        .collect();

    let cubic_r = SO3Spline::uniform_clamped(3, poses_r[..6].to_vec()).unwrap();
    let mut ws_r = cubic_r.workspace().unwrap();
    let u_knot = cubic_r.knots()[4];
    let left = cubic_r
        .eval_jet_with_workspace(u_knot, 3, Side::Left, &mut ws_r)
        .unwrap();
    let right = cubic_r
        .eval_jet_with_workspace(u_knot, 3, Side::Right, &mut ws_r)
        .unwrap();
    assert!(so3_dist(&left.pose, &right.pose) <= 32.0 * EPS);
    assert!(vec_diff_norm(&left.vel, &right.vel) <= 64.0 * EPS * (1.0 + vec_norm(&left.vel)));
    assert!(vec_diff_norm(&left.acc, &right.acc) <= 128.0 * EPS * (1.0 + vec_norm(&left.acc)));

    let quartic_t = SE3Spline::uniform_clamped(4, poses_t.clone()).unwrap();
    let mut ws_t = quartic_t.workspace().unwrap();
    let u_knot4 = quartic_t.knots()[5];
    let left4 = quartic_t
        .eval_jet_with_workspace(u_knot4, 3, Side::Left, &mut ws_t)
        .unwrap();
    let right4 = quartic_t
        .eval_jet_with_workspace(u_knot4, 3, Side::Right, &mut ws_t)
        .unwrap();
    assert!(se3_dist(&left4.pose, &right4.pose) <= 64.0 * EPS);
    assert!(vec_diff_norm(&left4.vel, &right4.vel) <= 128.0 * EPS * (1.0 + vec_norm(&left4.vel)));
    assert!(vec_diff_norm(&left4.acc, &right4.acc) <= 256.0 * EPS * (1.0 + vec_norm(&left4.acc)));
    assert!(
        vec_diff_norm(&left4.jerk, &right4.jerk) <= 512.0 * EPS * (1.0 + vec_norm(&left4.jerk))
    );

    let c0_knots = vec![0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0];
    let c0_r = SO3Spline::new(3, c0_knots, poses_r[..7].to_vec()).unwrap();
    let mut ws_c0 = c0_r.workspace().unwrap();
    let jl = c0_r
        .eval_jet_with_workspace(0.5, 3, Side::Left, &mut ws_c0)
        .unwrap();
    let jr = c0_r
        .eval_jet_with_workspace(0.5, 3, Side::Right, &mut ws_c0)
        .unwrap();
    assert!(so3_dist(&jl.pose, &poses_r[3]) <= 32.0 * EPS);
    assert!(so3_dist(&jr.pose, &poses_r[3]) <= 32.0 * EPS);
    assert!(vec_diff_norm(&jl.vel, &jr.vel) > 1e-2);
}

#[test]
fn spatial_derivatives_and_time_reparameterization_chain_rule() {
    let poses_r = vec![
        SO3::exp(&[0.1, -0.3, 0.2]).unwrap(),
        SO3::exp(&[0.5, 0.4, -0.3]).unwrap(),
        SO3::exp(&[-0.4, 0.8, 0.5]).unwrap(),
        SO3::exp(&[0.7, -0.2, 0.9]).unwrap(),
        SO3::exp(&[-0.6, -0.5, 0.1]).unwrap(),
        SO3::exp(&[0.2, 0.6, -0.7]).unwrap(),
    ];
    let poses_t: Vec<SE3> = poses_r
        .iter()
        .enumerate()
        .map(|(i, &r)| {
            let f = i as f64;
            SE3::from_rot_trans(r, [0.3 * f, -0.5 * (f * 0.8).cos(), 0.7 * (f * 0.4).sin()])
                .unwrap()
        })
        .collect();

    let sp_r = SO3Spline::uniform_clamped(4, poses_r).unwrap();
    let sp_t = SE3Spline::uniform_clamped(4, poses_t).unwrap();

    let s_of_t = |t: f64| 0.15 + 0.4 * t + 0.2 * t * t + 0.1 * t * t * t;
    let s_dot_of_t = |t: f64| 0.4 + 0.4 * t + 0.3 * t * t;
    let s_ddot_of_t = |t: f64| 0.4 + 0.6 * t;
    let s_dddot_of_t = |_t: f64| 0.6;

    let t = 0.55;
    let s = s_of_t(t);
    let h = 1e-6;

    let jr = sp_r.eval_jet(s, 3).unwrap();
    let (vr, ar, jkr) = jr.time_derivatives(s_dot_of_t(t), s_ddot_of_t(t), s_dddot_of_t(t));
    let rp = sp_r.eval(s_of_t(t + h)).unwrap();
    let rm = sp_r.eval(s_of_t(t - h)).unwrap();
    let r0 = jr.pose;
    let dp_r = rp.rminus(&r0);
    let dm_r = rm.rminus(&r0);
    let fd_vr = [
        (dp_r[0] - dm_r[0]) / (2.0 * h),
        (dp_r[1] - dm_r[1]) / (2.0 * h),
        (dp_r[2] - dm_r[2]) / (2.0 * h),
    ];
    assert!(vec_diff_norm(&vr, &fd_vr) <= 1e-8 * (1.0 + vec_norm(&vr)));

    let (vr_p, ar_p, _) = sp_r.eval_jet(s_of_t(t + h), 3).unwrap().time_derivatives(
        s_dot_of_t(t + h),
        s_ddot_of_t(t + h),
        s_dddot_of_t(t + h),
    );
    let (vr_m, ar_m, _) = sp_r.eval_jet(s_of_t(t - h), 3).unwrap().time_derivatives(
        s_dot_of_t(t - h),
        s_ddot_of_t(t - h),
        s_dddot_of_t(t - h),
    );
    let fd_ar = [
        (vr_p[0] - vr_m[0]) / (2.0 * h),
        (vr_p[1] - vr_m[1]) / (2.0 * h),
        (vr_p[2] - vr_m[2]) / (2.0 * h),
    ];
    let fd_jkr = [
        (ar_p[0] - ar_m[0]) / (2.0 * h),
        (ar_p[1] - ar_m[1]) / (2.0 * h),
        (ar_p[2] - ar_m[2]) / (2.0 * h),
    ];
    assert!(vec_diff_norm(&ar, &fd_ar) <= 1e-8 * (1.0 + vec_norm(&ar)));
    assert!(vec_diff_norm(&jkr, &fd_jkr) <= 1e-8 * (1.0 + vec_norm(&jkr)));

    let jt = sp_t.eval_jet(s, 3).unwrap();
    let (vt, at, jkt) = jt.time_derivatives(s_dot_of_t(t), s_ddot_of_t(t), s_dddot_of_t(t));
    let tp = sp_t.eval(s_of_t(t + h)).unwrap();
    let tm = sp_t.eval(s_of_t(t - h)).unwrap();
    let dp_t = tp.rminus(&jt.pose).unwrap();
    let dm_t = tm.rminus(&jt.pose).unwrap();
    let mut fd_vt = [0.0; 6];
    for k in 0..6 {
        fd_vt[k] = (dp_t[k] - dm_t[k]) / (2.0 * h);
    }
    assert!(vec_diff_norm(&vt, &fd_vt) <= 1e-8 * (1.0 + vec_norm(&vt)));

    let (vt_p, at_p, _) = sp_t.eval_jet(s_of_t(t + h), 3).unwrap().time_derivatives(
        s_dot_of_t(t + h),
        s_ddot_of_t(t + h),
        s_dddot_of_t(t + h),
    );
    let (vt_m, at_m, _) = sp_t.eval_jet(s_of_t(t - h), 3).unwrap().time_derivatives(
        s_dot_of_t(t - h),
        s_ddot_of_t(t - h),
        s_dddot_of_t(t - h),
    );
    let mut fd_at = [0.0; 6];
    let mut fd_jkt = [0.0; 6];
    for k in 0..6 {
        fd_at[k] = (vt_p[k] - vt_m[k]) / (2.0 * h);
        fd_jkt[k] = (at_p[k] - at_m[k]) / (2.0 * h);
    }
    assert!(vec_diff_norm(&at, &fd_at) <= 1e-8 * (1.0 + vec_norm(&at)));
    assert!(vec_diff_norm(&jkt, &fd_jkt) <= 1e-8 * (1.0 + vec_norm(&jkt)));

    let hs = 1e-6;
    let jr_p = sp_r.eval_jet(s + hs, 3).unwrap();
    let jr_m = sp_r.eval_jet(s - hs, 3).unwrap();
    let sv_r = jr.spatial_vel();
    let sa_r = jr.spatial_acc();
    let sj_r = jr.spatial_jerk();
    let ld_p = jr_p.pose.lminus(&jr.pose);
    let ld_m = jr_m.pose.lminus(&jr.pose);
    let fd_sv_r = [
        (ld_p[0] - ld_m[0]) / (2.0 * hs),
        (ld_p[1] - ld_m[1]) / (2.0 * hs),
        (ld_p[2] - ld_m[2]) / (2.0 * hs),
    ];
    let sv_rp = jr_p.spatial_vel();
    let sv_rm = jr_m.spatial_vel();
    let sa_rp = jr_p.spatial_acc();
    let sa_rm = jr_m.spatial_acc();
    let fd_sa_r = [
        (sv_rp[0] - sv_rm[0]) / (2.0 * hs),
        (sv_rp[1] - sv_rm[1]) / (2.0 * hs),
        (sv_rp[2] - sv_rm[2]) / (2.0 * hs),
    ];
    let fd_sj_r = [
        (sa_rp[0] - sa_rm[0]) / (2.0 * hs),
        (sa_rp[1] - sa_rm[1]) / (2.0 * hs),
        (sa_rp[2] - sa_rm[2]) / (2.0 * hs),
    ];
    assert!(vec_diff_norm(&sv_r, &fd_sv_r) <= 1e-8 * (1.0 + vec_norm(&sv_r)));
    assert!(vec_diff_norm(&sa_r, &fd_sa_r) <= 1e-8 * (1.0 + vec_norm(&sa_r)));
    assert!(vec_diff_norm(&sj_r, &fd_sj_r) <= 1e-8 * (1.0 + vec_norm(&sj_r)));
}

#[test]
fn clustered_knots_cubic_telescoping_jerk_accuracy() {
    for &h in &[1e-8_f64, 1e-10_f64] {
        let b = 1.0 + h;
        let knots = vec![
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            b,
            1.0 + 2.0 * h,
            1.0 + 3.0 * h,
            2.0,
            2.0,
            2.0,
            2.0,
        ];
        let xs = [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let poses: Vec<SE3> = xs
            .iter()
            .map(|&x| SE3::from_rot_trans(SO3::identity(), [x, 0.0, 0.0]).unwrap())
            .collect();
        let sp = SE3Spline::new(3, knots, poses).unwrap();
        let mut ws = sp.workspace().unwrap();
        let u = 1.0 + 0.5 * h;

        let denom = (b - 1.0) * b * b;
        let du = b - u;
        let exact_pos = 1.0 - (du * du * du) / denom;
        let exact_vel = (3.0 * du * du) / denom;
        let exact_acc = (-6.0 * du) / denom;
        let exact_jerk = 6.0 / denom;

        let j_stack = sp.eval_jet(u, 3).unwrap();
        let j_ws = sp
            .eval_jet_with_workspace(u, 3, Side::Right, &mut ws)
            .unwrap();
        assert_eq!(j_stack, j_ws);

        assert!((j_stack.pose.translation()[0] - exact_pos).abs() <= 64.0 * EPS);
        assert!(
            (j_stack.vel[0] - exact_vel).abs() <= 64.0 * EPS * exact_vel.abs().max(1.0),
            "h={h:e}: vel={} exact={exact_vel}",
            j_stack.vel[0]
        );
        assert!(
            (j_stack.acc[0] - exact_acc).abs() <= 64.0 * EPS * exact_acc.abs().max(1.0),
            "h={h:e}: acc={} exact={exact_acc}",
            j_stack.acc[0]
        );
        let jerk_rel_err = (j_stack.jerk[0] - exact_jerk).abs() / exact_jerk.abs().max(1.0);
        println!(
            "clustered cubic h={h:e}: got_jerk={:.12e} exact_jerk={:.12e} rel_err={jerk_rel_err:e}",
            j_stack.jerk[0], exact_jerk
        );
        assert!(
            jerk_rel_err <= 64.0 * EPS,
            "h={h:e}: jerk={} exact={exact_jerk} rel_err={jerk_rel_err:e}",
            j_stack.jerk[0]
        );
    }
}

#[test]
fn high_degree_above_stack_limit_matches_workspace() {
    let p = 18;
    let count = p + 3;
    let poses_r: Vec<SO3> = (0..count)
        .map(|i| {
            let f = i as f64 * 0.1;
            SO3::exp(&[0.2 * f.sin(), 0.2 * f.cos(), 0.1 * f]).unwrap()
        })
        .collect();
    let sp = SO3Spline::uniform_clamped(p, poses_r).unwrap();
    let mut ws = sp.workspace().unwrap();
    for step in 0..=8 {
        let u = step as f64 / 8.0;
        let a = sp.eval_jet(u, 3).unwrap();
        let b = sp
            .eval_jet_with_workspace(u, 3, Side::Right, &mut ws)
            .unwrap();
        assert_eq!(a, b);
    }
}

#[test]
fn high_degree_fallback_matches_upstream_basis_and_ders() {
    for &p in &[17usize, 18, 34] {
        let count = p + 2;
        let knots = generate_uniform(p, count).unwrap();
        let n = count - 1;
        let span_left = find_span_side(n, p, 0.5, &knots, Side::Left).unwrap();
        let stride = p + 1;
        let mut basis_got = vec![0.0; stride];
        basis_funs_with_scratch(span_left, 0.5, p, &knots, &mut basis_got);
        let basis_ref = basis_funs(span_left, 0.5, p, &knots).unwrap();
        for (j, (&got, &expected)) in basis_got.iter().zip(basis_ref.iter()).enumerate() {
            let tol = 16.0 * EPS * expected.abs().max(1.0);
            assert!(
                (got - expected).abs() <= tol,
                "p={p} Side::Left basis[{j}]: got={got} expected={expected} diff={:e} tol={tol:e}",
                (got - expected).abs()
            );
        }

        let lower_knots = &knots[1..knots.len() - 1];
        let p_lo = p - 1;
        let lo_stride = p;
        let order_lo = 3usize;
        let mut ders_got = vec![0.0; (order_lo + 1) * lo_stride];
        let mut ndu = vec![0.0; lo_stride * lo_stride];
        let mut a0 = vec![0.0; lo_stride];
        let mut a1 = vec![0.0; lo_stride];
        ders_basis_funs_with_scratch(
            span_left - 1,
            0.5,
            p_lo,
            order_lo,
            lower_knots,
            &mut ders_got,
            &mut ndu,
            &mut a0,
            &mut a1,
        );
        let ders_ref = ders_basis_funs(span_left - 1, 0.5, p_lo, order_lo, lower_knots).unwrap();
        for (idx, (&got, &expected)) in ders_got.iter().zip(ders_ref.iter()).enumerate() {
            let tol = 16.0 * EPS * expected.abs().max(1.0);
            assert!(
                (got - expected).abs() <= tol,
                "p={p} Side::Left ders[{idx}]: got={got} expected={expected} diff={:e} tol={tol:e}",
                (got - expected).abs()
            );
        }

        let mut fm_knots = Vec::with_capacity(3 * (p + 1));
        fm_knots.extend(std::iter::repeat_n(0.0, p + 1));
        fm_knots.extend(std::iter::repeat_n(0.5, p + 1));
        fm_knots.extend(std::iter::repeat_n(1.0, p + 1));
        let fm_n = 2 * (p + 1) - 1;
        let fm_lower_knots = &fm_knots[1..fm_knots.len() - 1];
        for &side in &[Side::Left, Side::Right] {
            for &u in &[0.25, 0.5, 0.75] {
                let sp = find_span_side(fm_n, p, u, &fm_knots, side).unwrap();
                basis_funs_with_scratch(sp, u, p, &fm_knots, &mut basis_got);
                let b_ref = basis_funs(sp, u, p, &fm_knots).unwrap();
                for (j, (&got, &expected)) in basis_got.iter().zip(b_ref.iter()).enumerate() {
                    let tol = 16.0 * EPS * expected.abs().max(1.0);
                    assert!(
                        (got - expected).abs() <= tol,
                        "full-mult p={p} side={side:?} u={u} basis[{j}]: got={got} expected={expected}"
                    );
                }

                ders_basis_funs_with_scratch(
                    sp - 1,
                    u,
                    p_lo,
                    order_lo,
                    fm_lower_knots,
                    &mut ders_got,
                    &mut ndu,
                    &mut a0,
                    &mut a1,
                );
                let d_ref = ders_basis_funs(sp - 1, u, p_lo, order_lo, fm_lower_knots).unwrap();
                for (idx, (&got, &expected)) in ders_got.iter().zip(d_ref.iter()).enumerate() {
                    let tol = 16.0 * EPS * expected.abs().max(1.0);
                    assert!(
                        (got - expected).abs() <= tol,
                        "full-mult p={p} side={side:?} u={u} ders[{idx}]: got={got} expected={expected}"
                    );
                }
            }
        }
    }
}

#[test]
fn subnormal_span_side_left_order_zero_no_overflow() {
    let u = 1e-310_f64;
    for &p in &[16usize, 17, 18, 34, 66] {
        let count = p + 2;
        let mut knots = Vec::with_capacity(2 * p + 3);
        knots.extend(std::iter::repeat_n(0.0, p + 1));
        knots.push(u);
        knots.extend(std::iter::repeat_n(1.0, p + 1));
        let poses: Vec<SO3> = (0..count)
            .map(|i| SO3::exp(&[0.0, 0.0, 0.01 * i as f64]).unwrap())
            .collect();
        let sp = SO3Spline::new(p, knots.clone(), poses).unwrap();
        let mut ws = sp.workspace().unwrap();
        let jet = sp
            .eval_jet_with_workspace(u, 0, Side::Left, &mut ws)
            .unwrap();
        assert!(jet.pose.quaternion().iter().all(|x| x.is_finite()));

        let span_left = find_span_side(count - 1, p, u, &knots, Side::Left).unwrap();
        let stride = p + 1;
        let mut basis_got = vec![0.0; stride];
        basis_funs_with_scratch(span_left, u, p, &knots, &mut basis_got);
        let mut basis_ref = vec![0.0; stride];
        let mut left = vec![0.0; stride];
        let mut right = vec![0.0; stride];
        basis_funs_into(
            span_left,
            u,
            p,
            &knots,
            &mut basis_ref,
            &mut left,
            &mut right,
        )
        .unwrap();

        let sum: f64 = basis_got.iter().sum();
        assert!(
            (sum - 1.0).abs() <= 16.0 * EPS,
            "subnormal span p={p}: partition of unity sum={sum}"
        );
        for (j, (&got, &expected)) in basis_got.iter().zip(basis_ref.iter()).enumerate() {
            assert!(
                (got - expected).abs() <= 16.0 * EPS,
                "subnormal span p={p} basis[{j}]: got={got} expected={expected}"
            );
        }

        let mut ders_got = vec![0.0; stride];
        let mut ndu = vec![0.0; stride * stride];
        let mut a0 = vec![0.0; stride];
        let mut a1 = vec![0.0; stride];
        ders_basis_funs_with_scratch(
            span_left,
            u,
            p,
            0,
            &knots,
            &mut ders_got,
            &mut ndu,
            &mut a0,
            &mut a1,
        );
        let ders_sum: f64 = ders_got.iter().sum();
        assert!(
            (ders_sum - 1.0).abs() <= 16.0 * EPS,
            "subnormal span p={p} ders order=0 sum={ders_sum}"
        );
        for (j, (&got, &expected)) in ders_got.iter().zip(basis_ref.iter()).enumerate() {
            assert!(
                (got - expected).abs() <= 16.0 * EPS,
                "subnormal span p={p} ders[{j}]: got={got} expected={expected}"
            );
        }
    }
}
