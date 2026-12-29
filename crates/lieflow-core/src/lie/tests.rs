use std::f64::consts::{PI, TAU};

use crate::error::LieError;
use crate::lie::mat::{
    mat3_det, mat3_frobenius_norm, mat3_identity, mat3_mul, mat3_mul_vec, mat3_sub, mat3_transpose,
    mat4_frobenius_diff, mat4_mul, mat6_frobenius_norm, mat6_identity, mat6_mul, mat6_mul_vec,
    mat6_sub, vec3_norm, vec3_scale, vec3_sub,
};
use crate::lie::se3::SE3;
use crate::lie::so3::SO3;
use crate::lie::taylor::{
    half_theta_cot_half_theta_coeff, one_minus_cos_over_theta_sq, se3_q_coeffs, sin_over_theta,
    theta_minus_sin_over_theta_cubed, SMALL_ANGLE_THRESHOLD, SMALL_ANGLE_THRESHOLD_SQ,
};

const EPS: f64 = f64::EPSILON;

struct Xorshift64 {
    state: u64,
}

impl Xorshift64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        lo + (hi - lo) * u
    }

    fn unit_vec3(&mut self) -> [f64; 3] {
        loop {
            let v = [
                self.uniform(-1.0, 1.0),
                self.uniform(-1.0, 1.0),
                self.uniform(-1.0, 1.0),
            ];
            let n = vec3_norm(&v);
            if n > 1e-6 {
                return vec3_scale(1.0 / n, &v);
            }
        }
    }

    fn so3(&mut self) -> SO3 {
        let axis = self.unit_vec3();
        let angle = self.uniform(0.0, PI - 1e-3);
        let omega = vec3_scale(angle, &axis);
        SO3::exp(&omega).unwrap()
    }

    fn se3(&mut self) -> SE3 {
        let rot = self.so3();
        let trans = [
            self.uniform(-5.0, 5.0),
            self.uniform(-5.0, 5.0),
            self.uniform(-5.0, 5.0),
        ];
        SE3::from_rot_trans(rot, trans).unwrap()
    }
}

fn vec6_norm(v: &[f64; 6]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn vec6_diff_norm(a: &[f64; 6], b: &[f64; 6]) -> f64 {
    let mut sum = 0.0;
    for i in 0..6 {
        let d = a[i] - b[i];
        sum += d * d;
    }
    sum.sqrt()
}

#[test]
fn so3_unit_norm_orthogonality_and_determinant() {
    let mut rng = Xorshift64::new(0x5EED_0001);
    for _ in 0..200 {
        let q = SO3::from_quaternion(
            rng.uniform(-3.0, 3.0),
            rng.uniform(-3.0, 3.0),
            rng.uniform(-3.0, 3.0),
            rng.uniform(-3.0, 3.0),
        )
        .unwrap();
        let [w, x, y, z] = q.quaternion();
        let norm = (w * w + x * x + y * y + z * z).sqrt();
        assert!((norm - 1.0).abs() <= 4.0 * EPS);

        let r = q.to_matrix();
        let rtr = mat3_mul(&mat3_transpose(&r), &r);
        let ortho_err = mat3_frobenius_norm(&mat3_sub(&rtr, &mat3_identity()));
        assert!(ortho_err <= 8.0 * EPS, "ortho_err={ortho_err:e}");

        let det = mat3_det(&r);
        assert!(
            (det - 1.0).abs() <= 8.0 * EPS,
            "det_err={:e}",
            (det - 1.0).abs()
        );
    }
}

#[test]
fn so3_quaternion_matrix_roundtrip_and_antipodal_equivalence() {
    let mut rng = Xorshift64::new(0x5EED_0002);
    let mut samples = Vec::new();
    for _ in 0..100 {
        samples.push(rng.so3());
    }
    let pi_axes = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0 / 3.0_f64.sqrt(); 3],
        [
            1.0 / 14.0_f64.sqrt(),
            -2.0 / 14.0_f64.sqrt(),
            3.0 / 14.0_f64.sqrt(),
        ],
    ];
    for axis in pi_axes {
        samples.push(SO3::exp(&vec3_scale(PI, &axis)).unwrap());
    }

    for r in samples {
        let m = r.to_matrix();
        let r_back = SO3::from_matrix(&m).unwrap();
        let m_back = r_back.to_matrix();
        let err = mat3_frobenius_norm(&mat3_sub(&m, &m_back));
        assert!(err <= 8.0 * EPS, "matrix roundtrip err={err:e}");

        let [w, x, y, z] = r.quaternion();
        let neg_r = SO3::from_quaternion(-w, -x, -y, -z).unwrap();
        let neg_err = mat3_frobenius_norm(&mat3_sub(&m, &neg_r.to_matrix()));
        assert!(neg_err <= 8.0 * EPS, "antipodal err={neg_err:e}");

        let p = [
            rng.uniform(-2.0, 2.0),
            rng.uniform(-2.0, 2.0),
            rng.uniform(-2.0, 2.0),
        ];
        let act_err = vec3_norm(&vec3_sub(&r.act(&p), &neg_r.act(&p)));
        assert!(act_err <= 8.0 * EPS * vec3_norm(&p).max(1.0));
    }
}

#[test]
fn se3_matrix_roundtrip() {
    let mut rng = Xorshift64::new(0x5EED_0003);
    for _ in 0..100 {
        let t = rng.se3();
        let m = t.to_matrix();
        let t_back = SE3::from_matrix(&m).unwrap();
        let err = mat4_frobenius_diff(&m, &t_back.to_matrix());
        assert!(err <= 8.0 * EPS * (1.0 + vec3_norm(&t.translation())));
    }
}

#[test]
fn so3_and_se3_exp_log_roundtrips() {
    let mut rng = Xorshift64::new(0x5EED_0004);
    for _ in 0..150 {
        let axis = rng.unit_vec3();
        let angle = rng.uniform(0.0, PI - 1e-4);
        let omega = vec3_scale(angle, &axis);
        let r = SO3::exp(&omega).unwrap();
        let omega_back = r.log();
        let scale = 1.0 + angle;
        let err = vec3_norm(&vec3_sub(&omega, &omega_back));
        assert!(
            err <= 16.0 * EPS * scale,
            "so3 exp/log err={err:e} angle={angle}"
        );

        let rho = [
            rng.uniform(-3.0, 3.0),
            rng.uniform(-3.0, 3.0),
            rng.uniform(-3.0, 3.0),
        ];
        let xi = [rho[0], rho[1], rho[2], omega[0], omega[1], omega[2]];
        let t = SE3::exp(&xi).unwrap();
        let xi_back = t.log().unwrap();
        let se3_scale = 1.0 + vec6_norm(&xi);
        let se3_err = vec6_diff_norm(&xi, &xi_back);
        assert!(
            se3_err <= 32.0 * EPS * se3_scale,
            "se3 exp/log err={se3_err:e} angle={angle}"
        );
    }

    let pi_axes = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0 / 3.0_f64.sqrt(); 3],
    ];
    for axis in pi_axes {
        let omega = vec3_scale(PI, &axis);
        let r = SO3::exp(&omega).unwrap();
        let log_r = r.log();
        let r_back = SO3::exp(&log_r).unwrap();
        let mat_err = mat3_frobenius_norm(&mat3_sub(&r.to_matrix(), &r_back.to_matrix()));
        assert!(mat_err <= 16.0 * EPS, "so3 pi roundtrip err={mat_err:e}");

        let xi = [1.2, -0.7, 2.3, omega[0], omega[1], omega[2]];
        let t = SE3::exp(&xi).unwrap();
        let log_t = t.log().unwrap();
        let t_back = SE3::exp(&log_t).unwrap();
        let t_err = mat4_frobenius_diff(&t.to_matrix(), &t_back.to_matrix());
        assert!(t_err <= 32.0 * EPS * 4.0, "se3 pi roundtrip err={t_err:e}");
    }
}

#[test]
fn group_axioms_and_boxplus_boxminus() {
    let mut rng = Xorshift64::new(0x5EED_0005);
    for _ in 0..80 {
        let a = rng.so3();
        let b = rng.so3();
        let c = rng.so3();
        let p = [
            rng.uniform(-4.0, 4.0),
            rng.uniform(-4.0, 4.0),
            rng.uniform(-4.0, 4.0),
        ];

        let lhs = a.compose(&b).compose(&c);
        let rhs = a.compose(&b.compose(&c));
        assert!(mat3_frobenius_norm(&mat3_sub(&lhs.to_matrix(), &rhs.to_matrix())) <= 16.0 * EPS);

        let id1 = a.compose(&a.inverse());
        let id2 = a.inverse().compose(&a);
        assert!(mat3_frobenius_norm(&mat3_sub(&id1.to_matrix(), &mat3_identity())) <= 16.0 * EPS);
        assert!(mat3_frobenius_norm(&mat3_sub(&id2.to_matrix(), &mat3_identity())) <= 16.0 * EPS);

        let act1 = a.compose(&b).act(&p);
        let act2 = a.act(&b.act(&p));
        assert!(vec3_norm(&vec3_sub(&act1, &act2)) <= 16.0 * EPS * (1.0 + vec3_norm(&p)));

        let r_reconstructed = a.rplus(&b.rminus(&a)).unwrap();
        assert!(
            mat3_frobenius_norm(&mat3_sub(&r_reconstructed.to_matrix(), &b.to_matrix()))
                <= 16.0 * EPS
        );
        let l_reconstructed = SO3::lplus(&b.lminus(&a), &a).unwrap();
        assert!(
            mat3_frobenius_norm(&mat3_sub(&l_reconstructed.to_matrix(), &b.to_matrix()))
                <= 16.0 * EPS
        );

        let ta = rng.se3();
        let tb = rng.se3();
        let tc = rng.se3();
        let se3_scale = 1.0
            + vec3_norm(&ta.translation())
            + vec3_norm(&tb.translation())
            + vec3_norm(&tc.translation());
        let tlhs = ta.compose(&tb).compose(&tc);
        let trhs = ta.compose(&tb.compose(&tc));
        assert!(
            mat4_frobenius_diff(&tlhs.to_matrix(), &trhs.to_matrix()) <= 16.0 * EPS * se3_scale
        );

        let tid1 = ta.compose(&ta.inverse());
        let tid2 = ta.inverse().compose(&ta);
        assert!(
            mat4_frobenius_diff(&tid1.to_matrix(), &SE3::identity().to_matrix())
                <= 16.0 * EPS * se3_scale
        );
        assert!(
            mat4_frobenius_diff(&tid2.to_matrix(), &SE3::identity().to_matrix())
                <= 16.0 * EPS * se3_scale
        );

        let tact1 = ta.compose(&tb).act(&p);
        let tact2 = ta.act(&tb.act(&p));
        assert!(vec3_norm(&vec3_sub(&tact1, &tact2)) <= 16.0 * EPS * (se3_scale + vec3_norm(&p)));

        let tr_rec = ta.rplus(&tb.rminus(&ta).unwrap()).unwrap();
        assert!(
            mat4_frobenius_diff(&tr_rec.to_matrix(), &tb.to_matrix()) <= 32.0 * EPS * se3_scale
        );
        let tl_rec = SE3::lplus(&tb.lminus(&ta).unwrap(), &ta).unwrap();
        assert!(
            mat4_frobenius_diff(&tl_rec.to_matrix(), &tb.to_matrix()) <= 32.0 * EPS * se3_scale
        );
    }
}

#[test]
fn adjoint_identities() {
    let mut rng = Xorshift64::new(0x5EED_0006);
    for _ in 0..80 {
        let r1 = rng.so3();
        let r2 = rng.so3();
        let omega = [
            rng.uniform(-1.0, 1.0),
            rng.uniform(-1.0, 1.0),
            rng.uniform(-1.0, 1.0),
        ];

        let ad_omega = mat3_mul_vec(&r1.adjoint(), &omega);
        let conj_hat = mat3_mul(
            &mat3_mul(&r1.to_matrix(), &SO3::hat(&omega)),
            &r1.inverse().to_matrix(),
        );
        let vee_conj = SO3::vee(&conj_hat);
        assert!(vec3_norm(&vec3_sub(&ad_omega, &vee_conj)) <= 32.0 * EPS);

        let ad_prod = mat3_mul(&r1.adjoint(), &r2.adjoint());
        assert!(mat3_frobenius_norm(&mat3_sub(&r1.compose(&r2).adjoint(), &ad_prod)) <= 32.0 * EPS);

        let ad_inv = mat3_mul(&r1.adjoint(), &r1.inverse().adjoint());
        assert!(mat3_frobenius_norm(&mat3_sub(&ad_inv, &mat3_identity())) <= 32.0 * EPS);

        let conj_exp = r1
            .compose(&SO3::exp(&omega).unwrap())
            .compose(&r1.inverse());
        let exp_ad = SO3::exp(&ad_omega).unwrap();
        assert!(
            mat3_frobenius_norm(&mat3_sub(&conj_exp.to_matrix(), &exp_ad.to_matrix()))
                <= 32.0 * EPS
        );

        let t1 = rng.se3();
        let t2 = rng.se3();
        let xi = [
            rng.uniform(-1.0, 1.0),
            rng.uniform(-1.0, 1.0),
            rng.uniform(-1.0, 1.0),
            rng.uniform(-1.0, 1.0),
            rng.uniform(-1.0, 1.0),
            rng.uniform(-1.0, 1.0),
        ];
        let scale =
            1.0 + vec3_norm(&t1.translation()) + vec3_norm(&t2.translation()) + vec6_norm(&xi);

        let ad_xi = mat6_mul_vec(&t1.adjoint(), &xi);
        let t1_m = t1.to_matrix();
        let t1_inv_m = t1.inverse().to_matrix();
        let conj_se3_hat = mat4_mul(&mat4_mul(&t1_m, &SE3::hat(&xi)), &t1_inv_m);
        let vee_se3 = SE3::vee(&conj_se3_hat);
        assert!(vec6_diff_norm(&ad_xi, &vee_se3) <= 32.0 * EPS * scale * scale);

        let ad_t_prod = mat6_mul(&t1.adjoint(), &t2.adjoint());
        assert!(
            mat6_frobenius_norm(&mat6_sub(&t1.compose(&t2).adjoint(), &ad_t_prod))
                <= 32.0 * EPS * scale * scale
        );

        let ad_t_inv = mat6_mul(&t1.adjoint(), &t1.inverse().adjoint());
        assert!(
            mat6_frobenius_norm(&mat6_sub(&ad_t_inv, &mat6_identity()))
                <= 32.0 * EPS * scale * scale
        );

        let conj_t_exp = t1.compose(&SE3::exp(&xi).unwrap()).compose(&t1.inverse());
        let exp_ad_t = SE3::exp(&ad_xi).unwrap();
        assert!(
            mat4_frobenius_diff(&conj_t_exp.to_matrix(), &exp_ad_t.to_matrix())
                <= 32.0 * EPS * scale * scale
        );
    }
}

#[test]
fn jacobian_algebraic_identities_and_full_angle_sweep() {
    let mut rng = Xorshift64::new(0x5EED_0007);
    let angles = [
        0.0,
        1e-16,
        1e-12,
        1e-8,
        1e-5,
        1e-3,
        SMALL_ANGLE_THRESHOLD - 1e-12,
        SMALL_ANGLE_THRESHOLD,
        SMALL_ANGLE_THRESHOLD + 1e-12,
        0.5 * PI,
        PI - 1e-3,
        PI - 1e-6,
        PI - 1e-10,
        PI,
        2.0 * PI - 1e-3,
    ];

    for &theta in &angles {
        let axis = rng.unit_vec3();
        let omega = vec3_scale(theta, &axis);
        let neg_omega = vec3_scale(-1.0, &omega);
        let rho = [
            rng.uniform(-2.0, 2.0),
            rng.uniform(-2.0, 2.0),
            rng.uniform(-2.0, 2.0),
        ];
        let xi = [rho[0], rho[1], rho[2], omega[0], omega[1], omega[2]];
        let neg_xi = [-xi[0], -xi[1], -xi[2], -xi[3], -xi[4], -xi[5]];

        let jl = SO3::left_jacobian(&omega).unwrap();
        let jr = SO3::right_jacobian(&omega).unwrap();
        let jl_inv = SO3::left_jacobian_inv(&omega).unwrap();
        let jr_inv = SO3::right_jacobian_inv(&omega).unwrap();

        let scale_so3 = 1.0 + mat3_frobenius_norm(&jl_inv);
        assert!(
            mat3_frobenius_norm(&mat3_sub(&mat3_mul(&jl, &jl_inv), &mat3_identity()))
                <= 32.0 * EPS * scale_so3,
            "SO3 Jl*Jl_inv failed at theta={theta}"
        );
        assert!(
            mat3_frobenius_norm(&mat3_sub(&mat3_mul(&jr, &jr_inv), &mat3_identity()))
                <= 32.0 * EPS * scale_so3,
            "SO3 Jr*Jr_inv failed at theta={theta}"
        );
        let ad_jr = mat3_mul(&SO3::exp(&omega).unwrap().adjoint(), &jr);
        assert!(
            mat3_frobenius_norm(&mat3_sub(&jl, &ad_jr)) <= 32.0 * EPS,
            "SO3 Jl == Ad(exp)*Jr failed at theta={theta}"
        );
        let jl_neg = SO3::left_jacobian(&neg_omega).unwrap();
        assert!(mat3_frobenius_norm(&mat3_sub(&jr, &jl_neg)) <= 16.0 * EPS);

        let jl6 = SE3::left_jacobian(&xi).unwrap();
        let jr6 = SE3::right_jacobian(&xi).unwrap();
        let jl6_inv = SE3::left_jacobian_inv(&xi).unwrap();
        let jr6_inv = SE3::right_jacobian_inv(&xi).unwrap();

        let scale_se3 = (1.0 + mat6_frobenius_norm(&jl6_inv)) * (1.0 + mat6_frobenius_norm(&jl6));
        assert!(
            mat6_frobenius_norm(&mat6_sub(&mat6_mul(&jl6, &jl6_inv), &mat6_identity()))
                <= 32.0 * EPS * scale_se3,
            "SE3 Jl*Jl_inv failed at theta={theta}"
        );
        assert!(
            mat6_frobenius_norm(&mat6_sub(&mat6_mul(&jr6, &jr6_inv), &mat6_identity()))
                <= 32.0 * EPS * scale_se3,
            "SE3 Jr*Jr_inv failed at theta={theta}"
        );
        let ad_jr6 = mat6_mul(&SE3::exp(&xi).unwrap().adjoint(), &jr6);
        let ad_scale = 1.0 + mat6_frobenius_norm(&jl6) + mat6_frobenius_norm(&ad_jr6);
        assert!(
            mat6_frobenius_norm(&mat6_sub(&jl6, &ad_jr6)) <= 32.0 * EPS * ad_scale,
            "SE3 Jl == Ad(exp)*Jr failed at theta={theta}"
        );
        let jl6_neg = SE3::left_jacobian(&neg_xi).unwrap();
        assert!(mat6_frobenius_norm(&mat6_sub(&jr6, &jl6_neg)) <= 16.0 * EPS * ad_scale);
    }
}

#[test]
fn taylor_threshold_c0_continuity() {
    let below = f64::from_bits(SMALL_ANGLE_THRESHOLD.to_bits() - 1);
    let above = f64::from_bits(SMALL_ANGLE_THRESHOLD.to_bits() + 1);
    let below_sq = below * below;
    let above_sq = above * above;
    assert!(below_sq < SMALL_ANGLE_THRESHOLD_SQ);
    assert!(above_sq > SMALL_ANGLE_THRESHOLD_SQ);

    assert!((sin_over_theta(below_sq) - sin_over_theta(above_sq)).abs() <= 16.0 * EPS);
    assert!(
        (one_minus_cos_over_theta_sq(below_sq) - one_minus_cos_over_theta_sq(above_sq)).abs()
            <= 16.0 * EPS
    );
    assert!(
        (theta_minus_sin_over_theta_cubed(below_sq) - theta_minus_sin_over_theta_cubed(above_sq))
            .abs()
            <= 16.0 * EPS
    );
    let cot_b = half_theta_cot_half_theta_coeff(below).unwrap();
    let cot_a = half_theta_cot_half_theta_coeff(above).unwrap();
    assert!((cot_b - cot_a).abs() <= 16.0 * EPS);

    let (c1_b, c2_b, c3_b) = se3_q_coeffs(below_sq);
    let (c1_a, c2_a, c3_a) = se3_q_coeffs(above_sq);
    assert!((c1_b - c1_a).abs() <= 16.0 * EPS);
    assert!((c2_b - c2_a).abs() <= 16.0 * EPS);
    assert!((c3_b - c3_a).abs() <= 16.0 * EPS);
    assert!((c3_b - c3_a).abs() <= 16.0 * EPS * c3_b.abs());

    let axis = [1.0 / 3.0_f64.sqrt(); 3];
    let w_b = vec3_scale(below, &axis);
    let w_a = vec3_scale(above, &axis);
    let xi_b = [1.0, -0.5, 0.75, w_b[0], w_b[1], w_b[2]];
    let xi_a = [1.0, -0.5, 0.75, w_a[0], w_a[1], w_a[2]];

    assert!(
        mat3_frobenius_norm(&mat3_sub(
            &SO3::left_jacobian(&w_b).unwrap(),
            &SO3::left_jacobian(&w_a).unwrap(),
        )) <= 16.0 * EPS
    );
    assert!(
        mat3_frobenius_norm(&mat3_sub(
            &SO3::left_jacobian_inv(&w_b).unwrap(),
            &SO3::left_jacobian_inv(&w_a).unwrap(),
        )) <= 16.0 * EPS
    );
    assert!(
        mat6_frobenius_norm(&mat6_sub(
            &SE3::left_jacobian(&xi_b).unwrap(),
            &SE3::left_jacobian(&xi_a).unwrap(),
        )) <= 16.0 * EPS
    );
    assert!(
        mat6_frobenius_norm(&mat6_sub(
            &SE3::left_jacobian_inv(&xi_b).unwrap(),
            &SE3::left_jacobian_inv(&xi_a).unwrap(),
        )) <= 16.0 * EPS
    );
}

#[test]
fn jacobian_singularity_at_two_pi_and_smooth_at_pi() {
    let pi_omega = [0.0, 0.0, PI];
    let jl_inv_pi = SO3::left_jacobian_inv(&pi_omega).unwrap();
    let jl_pi = SO3::left_jacobian(&pi_omega).unwrap();
    assert!(
        mat3_frobenius_norm(&mat3_sub(&mat3_mul(&jl_pi, &jl_inv_pi), &mat3_identity()))
            <= 16.0 * EPS
    );

    let two_pi_omega = [0.0, 0.0, 2.0 * PI];
    let err_l = SO3::left_jacobian_inv(&two_pi_omega).unwrap_err();
    assert!(
        matches!(err_l, LieError::JacobianSingularity { angle } if (angle - 2.0 * PI).abs() < 1e-12)
    );
    let err_r = SO3::right_jacobian_inv(&two_pi_omega).unwrap_err();
    assert!(
        matches!(err_r, LieError::JacobianSingularity { angle } if (angle - 2.0 * PI).abs() < 1e-12)
    );

    let two_pi_xi = [1.0, 2.0, 3.0, 0.0, 2.0 * PI, 0.0];
    assert!(matches!(
        SE3::left_jacobian_inv(&two_pi_xi),
        Err(LieError::JacobianSingularity { .. })
    ));
    assert!(matches!(
        SE3::right_jacobian_inv(&two_pi_xi),
        Err(LieError::JacobianSingularity { .. })
    ));

    let four_pi_omega = [4.0 * PI, 0.0, 0.0];
    assert!(matches!(
        SO3::left_jacobian_inv(&four_pi_omega),
        Err(LieError::JacobianSingularity { .. })
    ));

    for &k in &[1_u64, 2, 3, 8192, 10_000, 159_155, 1_000_000] {
        let a = (k as f64) * TAU;
        let omega = [0.0, 0.0, a];
        let xi = [1.0, 2.0, 3.0, 0.0, 0.0, a];
        assert!(
            matches!(
                SO3::left_jacobian_inv(&omega),
                Err(LieError::JacobianSingularity { angle }) if (angle - a).abs() <= 4.0 * EPS * a
            ),
            "SO3::left_jacobian_inv failed to detect singularity at k={k}"
        );
        assert!(
            matches!(
                SO3::right_jacobian_inv(&omega),
                Err(LieError::JacobianSingularity { angle }) if (angle - a).abs() <= 4.0 * EPS * a
            ),
            "SO3::right_jacobian_inv failed to detect singularity at k={k}"
        );
        assert!(
            matches!(
                SE3::left_jacobian_inv(&xi),
                Err(LieError::JacobianSingularity { angle }) if (angle - a).abs() <= 4.0 * EPS * a
            ),
            "SE3::left_jacobian_inv failed to detect singularity at k={k}"
        );
        assert!(
            matches!(
                SE3::right_jacobian_inv(&xi),
                Err(LieError::JacobianSingularity { angle }) if (angle - a).abs() <= 4.0 * EPS * a
            ),
            "SE3::right_jacobian_inv failed to detect singularity at k={k}"
        );
    }

    let near_two_pi = [0.0, 0.0, TAU - 1e-3];
    assert!(SO3::left_jacobian_inv(&near_two_pi).is_ok());
    assert!(SO3::right_jacobian_inv(&near_two_pi).is_ok());
    let near_two_pi_xi = [1.0, 2.0, 3.0, 0.0, 0.0, TAU - 1e-3];
    assert!(SE3::left_jacobian_inv(&near_two_pi_xi).is_ok());
    assert!(SE3::right_jacobian_inv(&near_two_pi_xi).is_ok());
}

#[test]
fn large_angle_overflow_free_exp_and_jacobians() {
    for &a in &[1e80_f64, 1e110_f64, 1e200_f64, 1e308_f64] {
        let omega = [0.0, 0.0, a];
        let r = SO3::exp(&omega).unwrap();
        let [w, x, y, z] = r.quaternion();
        assert!(w.is_finite() && x.is_finite() && y.is_finite() && z.is_finite());
        assert!(((w * w + x * x + y * y + z * z).sqrt() - 1.0).abs() <= 4.0 * EPS);
        assert!((w - (0.5 * a).cos()).abs() <= 4.0 * EPS);
        assert!((z - (0.5 * a).sin()).abs() <= 4.0 * EPS);

        let xi = [1.0, 0.0, 0.0, 0.0, 0.0, a];
        let t = SE3::exp(&xi).unwrap();
        let expected_tx = a.sin() / a;
        let sin_half = (0.5 * a).sin();
        let expected_ty = (2.0 * sin_half * sin_half) / a;
        assert!(t.translation()[0].abs() <= 1.0 / a);
        assert!(
            (t.translation()[0] - expected_tx).abs()
                <= 4.0 * EPS * expected_tx.abs().max(f64::MIN_POSITIVE)
        );
        assert!(
            (t.translation()[1] - expected_ty).abs()
                <= 4.0 * EPS * expected_ty.abs().max(f64::MIN_POSITIVE)
        );
        assert_eq!(t.translation()[2], 0.0);

        let jl3 = SO3::left_jacobian(&omega).unwrap();
        let jr3 = SO3::right_jacobian(&omega).unwrap();
        if a <= 1e200 {
            let jl3_inv = SO3::left_jacobian_inv(&omega).unwrap();
            let jr3_inv = SO3::right_jacobian_inv(&omega).unwrap();
            assert!(
                mat3_frobenius_norm(&mat3_sub(&mat3_mul(&jl3, &jl3_inv), &mat3_identity()))
                    <= 32.0 * EPS,
                "SO3 Jl*Jl_inv failed at a={a:e}"
            );
            assert!(
                mat3_frobenius_norm(&mat3_sub(&mat3_mul(&jr3, &jr3_inv), &mat3_identity()))
                    <= 32.0 * EPS,
                "SO3 Jr*Jr_inv failed at a={a:e}"
            );
        } else {
            match SO3::left_jacobian_inv(&omega) {
                Ok(jl3_inv) => {
                    assert!(
                        mat3_frobenius_norm(&mat3_sub(&mat3_mul(&jl3, &jl3_inv), &mat3_identity()))
                            <= 64.0 * EPS
                    );
                }
                Err(LieError::NonFiniteInput) => {}
                Err(other) => panic!("unexpected error at a={a:e}: {other:?}"),
            }
        }

        let jl6 = SE3::left_jacobian(&xi).unwrap();
        let jr6 = SE3::right_jacobian(&xi).unwrap();
        if a <= 1e110 {
            let expected_jl15 = -((2.0 * sin_half * sin_half) / a) / a;
            assert!(
                (jl6[1][5] - expected_jl15).abs() <= 8.0 * EPS * expected_jl15.abs(),
                "SE3 Jl[1][5] mismatch at a={a:e}: got={:e} expected={:e}",
                jl6[1][5],
                expected_jl15
            );
        }
        if a <= 1e200 {
            let jl6_inv = SE3::left_jacobian_inv(&xi).unwrap();
            let jr6_inv = SE3::right_jacobian_inv(&xi).unwrap();
            assert!(
                mat6_frobenius_norm(&mat6_sub(&mat6_mul(&jl6, &jl6_inv), &mat6_identity()))
                    <= 32.0 * EPS,
                "SE3 Jl*Jl_inv failed at a={a:e}"
            );
            assert!(
                mat6_frobenius_norm(&mat6_sub(&mat6_mul(&jr6, &jr6_inv), &mat6_identity()))
                    <= 32.0 * EPS,
                "SE3 Jr*Jr_inv failed at a={a:e}"
            );
        }

        for &sgn in &[1.0_f64, -1.0_f64] {
            let xi_scaled = [sgn * a, 0.0, 0.0, 0.0, 0.0, a];
            let jl_s = SE3::left_jacobian(&xi_scaled).unwrap();
            let jr_s = SE3::right_jacobian(&xi_scaled).unwrap();
            let expected_l = -sgn * (2.0 * sin_half * sin_half) / a;
            let expected_r = sgn * (2.0 * sin_half * sin_half) / a;
            assert_ne!(
                jl_s[1][5], 0.0,
                "premature underflow in Jl[1][5] at a={a:e}"
            );
            assert_ne!(
                jr_s[1][5], 0.0,
                "premature underflow in Jr[1][5] at a={a:e}"
            );
            assert!(
                (jl_s[1][5] - expected_l).abs()
                    <= 8.0 * EPS * expected_l.abs().max(f64::MIN_POSITIVE),
                "SE3 scaled Jl[1][5] mismatch at a={a:e}: got={:e} expected={:e}",
                jl_s[1][5],
                expected_l
            );
            assert!(
                (jr_s[1][5] - expected_r).abs()
                    <= 8.0 * EPS * expected_r.abs().max(f64::MIN_POSITIVE),
                "SE3 scaled Jr[1][5] mismatch at a={a:e}: got={:e} expected={:e}",
                jr_s[1][5],
                expected_r
            );
        }
    }

    for &oblique in &[
        [1e80_f64, 1e80_f64, 0.0],
        [1e80_f64, -1e80_f64, 1e80_f64],
        [1e308_f64, 1e308_f64, 0.0],
    ] {
        assert_eq!(SO3::exp(&oblique), Err(LieError::InvalidDomain));
        assert_eq!(SO3::left_jacobian(&oblique), Err(LieError::InvalidDomain));
        assert_eq!(SO3::right_jacobian(&oblique), Err(LieError::InvalidDomain));
        assert_eq!(
            SO3::left_jacobian_inv(&oblique),
            Err(LieError::InvalidDomain)
        );
        assert_eq!(
            SO3::right_jacobian_inv(&oblique),
            Err(LieError::InvalidDomain)
        );

        let xi_oblique = [1.0, -2.0, 0.5, oblique[0], oblique[1], oblique[2]];
        assert_eq!(SE3::exp(&xi_oblique), Err(LieError::InvalidDomain));
        assert_eq!(
            SE3::left_jacobian(&xi_oblique),
            Err(LieError::InvalidDomain)
        );
        assert_eq!(
            SE3::right_jacobian(&xi_oblique),
            Err(LieError::InvalidDomain)
        );
        assert_eq!(
            SE3::left_jacobian_inv(&xi_oblique),
            Err(LieError::InvalidDomain)
        );
        assert_eq!(
            SE3::right_jacobian_inv(&xi_oblique),
            Err(LieError::InvalidDomain)
        );
    }
}

#[test]
fn extreme_magnitude_act_inverse_vee_and_checked_plus() {
    let q = SO3::from_quaternion(0.0, 0.0, 0.0, 1.0).unwrap();
    let p = [1e308, 0.0, 0.0];
    assert_eq!(q.act(&p), [-1e308, 0.0, 0.0]);

    let t = SE3::from_rot_trans(q, p).unwrap();
    let t_inv = t.inverse();
    assert_eq!(t_inv.translation(), [1e308, 0.0, 0.0]);

    let omega_big = [1e308, -1e308, 0.5e308];
    assert_eq!(SO3::vee(&SO3::hat(&omega_big)), omega_big);

    let xi_big = [1e308, -1e308, 0.0, 1e308, 0.0, -1e308];
    assert_eq!(SE3::vee(&SE3::hat(&xi_big)), xi_big);

    let t_large = SE3::from_rot_trans(SO3::identity(), [1e308, 0.0, 0.0]).unwrap();
    let delta_overflow = [1e308, 0.0, 0.0, 0.0, 0.0, 0.0];
    assert_eq!(
        t_large.rplus(&delta_overflow),
        Err(LieError::NonFiniteInput)
    );
    assert_eq!(
        SE3::lplus(&delta_overflow, &t_large),
        Err(LieError::NonFiniteInput)
    );
}
